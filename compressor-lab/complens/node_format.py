"""Flat float-array model format for the CompLens runtime node (version 2).

Layout (all float32 values, see docs/hise-node-design.md):

    [0] magic 7031
    [1] format version (1)
    [2] total length N
    [3 .. 3+S)            scalar block, order = SCALARS
    then  curve           count, 64 x (overDb, grDb)
    then  release taus    count, 16 x (grDb, tauMs)
    then  sc filters      count, 2 x (kind, freqHz, q, gainDb)
    then  output table    count, range, 129 values   (end of version 1, 335 floats)
    then  extension block extCount, release_lin_db_s  (version 2, 337 floats)

Version 2 = version 1 unchanged + the extension block. The encoder always
writes version 2; the decoder also accepts version 1 (release_lin_db_s = 0).
Future fields are appended to the extension block and bump the version.

hise/ThirdParty/src/CompLensCore.h mirrors this layout (enum Scalar and the
offsets in namespace format). tests/test_node_format.py checks that the
scalar names agree.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .export import _clean_curve
from .model import CompressorParams
from .profiles import _v, get_profile

MAGIC = 7031.0
VERSION = 2
VERSION_1 = 1
HEADER = 3

CURVE_POINTS = 64
TAU_POINTS = 16
FILTER_SLOTS = 2
TABLE_VALUES = 129

# Enum mappings (value order is the stored float).
TOPOLOGY = ("feedforward", "feedback")
DETECTOR = ("peak", "rms")
STEREO_LINK = ("max", "mean", "sum", "independent")
RELEASE_MODE = ("single", "program", "dual", "auto")
OUTPUT_STAGE = ("none", "tanh", "clip", "table")
SIDECHAIN_SOURCE = ("input", "output", "external")
FILTER_KIND = ("highpass", "lowpass", "peaking", "lowshelf", "highshelf")
KNEE_SHAPE = ("quadratic", "hard", "smooth")

# The scalar block, in stored order. CompLensCore.h enum Scalar must match.
SCALARS = (
    "topology",
    "detector",
    "rms_window_ms",
    "detector_release_ms",
    "attack_ms",
    "release_ms",
    "release_mode",
    "release_fast_ms",
    "release_slow_ms",
    "release_fast_fraction",
    "release_memory_ms",
    "release_auto_depth",
    "release_auto_curve",
    "hold_ms",
    "threshold_db",
    "ratio",
    "knee_db",
    "knee_shape",
    "ratio_ref",
    "knee_ref",
    "makeup_db",
    "auto_makeup",
    "input_gain_db",
    "output_gain_db",
    "mix",
    "sidechain_source",
    "stereo_link",
    "output_stage",
    "output_drive",
    "clip_level",
)

CURVE_OFFSET = HEADER + len(SCALARS)
TAU_OFFSET = CURVE_OFFSET + 1 + 2 * CURVE_POINTS
FILTER_OFFSET = TAU_OFFSET + 1 + 2 * TAU_POINTS
TABLE_OFFSET = FILTER_OFFSET + 1 + 4 * FILTER_SLOTS
LENGTH_V1 = TABLE_OFFSET + 2 + TABLE_VALUES   # 335
EXT_OFFSET = LENGTH_V1
EXT_COUNT = 1                                  # fields in the version 2 extension
LENGTH = EXT_OFFSET + 1 + EXT_COUNT            # 337

NODE_PARAMETERS = ("Input", "Threshold", "Ratio", "Knee", "Attack", "Release",
                   "Makeup", "Mix", "Stereo Link", "SC Source", "SC HPF", "SC LPF")


def _enum(values: tuple[str, ...], name: str, what: str) -> float:
    try:
        return float(values.index(str(name).lower()))
    except ValueError:
        raise ValueError(f"unknown {what}: {name!r} (choose {', '.join(values)})") from None


def _fin(v: Any) -> float:
    v = float(v)
    return v if math.isfinite(v) else 0.0


def _f32(v: float) -> float:
    return float(np.float32(v))


def _clean_curve_full(curve: Any, points: int) -> list[tuple[float, float]]:
    """Curve cleaning that keeps the sub-threshold part (over_db < 0).

    export._clean_curve drops every point with over_db < -0.001, which removes
    the knee region that the fitted curves contain (e.g. 1.9 dB of GR at the
    threshold for the bus models), so a runtime core fed with it cannot match
    model.py. This keeps the same monotonic, non-negative GR rule, keeps the
    original points when there are <= `points` of them (exact), and otherwise
    resamples on a uniform grid from the first to the last point.
    """
    pairs = [(float(a), float(b)) for a, b in curve if math.isfinite(a) and math.isfinite(b)]
    pairs = [(a, b) for a, b in pairs if b >= -0.001]
    pairs.sort()
    if not pairs:
        return []
    xs = np.asarray([q[0] for q in pairs], dtype=np.float64)
    ys = np.maximum.accumulate(np.maximum(np.asarray([q[1] for q in pairs]), 0.0))
    if xs[-1] <= xs[0]:
        return [(0.0, 0.0)]
    if len(pairs) <= points:
        return [(float(a), float(b)) for a, b in zip(xs, ys)]
    gx = np.linspace(xs[0], xs[-1], points)
    gy = np.interp(gx, xs, ys)
    return [(float(a), float(b)) for a, b in zip(gx, gy)]


def _resample_pairs(pairs: list[tuple[float, float]], count: int) -> list[tuple[float, float]]:
    """Reduce a monotonic-x pair list to `count` points by linear interpolation."""
    if len(pairs) <= count:
        return pairs
    xs = np.asarray([p[0] for p in pairs], dtype=np.float64)
    ys = np.asarray([p[1] for p in pairs], dtype=np.float64)
    gx = np.linspace(xs[0], xs[-1], count)
    gy = np.interp(gx, xs, ys)
    return [(float(a), float(b)) for a, b in zip(gx, gy)]


def _scalar_values(p: CompressorParams) -> dict[str, float]:
    return {
        "topology": _enum(TOPOLOGY, p.topology, "topology"),
        "detector": _enum(DETECTOR, p.detector, "detector"),
        "rms_window_ms": p.rms_window_ms,
        "detector_release_ms": p.detector_release_ms,
        "attack_ms": p.attack_ms,
        "release_ms": p.release_ms,
        "release_mode": _enum(RELEASE_MODE, p.release_mode, "release_mode"),
        "release_fast_ms": p.release_fast_ms,
        "release_slow_ms": p.release_slow_ms,
        "release_fast_fraction": p.release_fast_fraction,
        "release_memory_ms": p.release_memory_ms,
        "release_auto_depth": p.release_auto_depth,
        "release_auto_curve": p.release_auto_curve,
        "hold_ms": p.hold_ms,
        "threshold_db": p.threshold_db,
        "ratio": p.ratio,
        "knee_db": p.knee_db,
        "knee_shape": _enum(KNEE_SHAPE, p.knee_shape, "knee_shape"),
        # Same fallbacks as export.generate_cpp_header (baked at export time).
        "ratio_ref": p.ratio_ref if p.ratio_ref > 1.001 else p.ratio,
        "knee_ref": p.knee_ref if p.knee_ref > 0.01 else p.knee_db,
        "makeup_db": p.makeup_db,
        "auto_makeup": p.auto_makeup,
        "input_gain_db": p.input_gain_db,
        "output_gain_db": p.output_gain_db,
        "mix": p.mix,
        "sidechain_source": _enum(SIDECHAIN_SOURCE, p.sidechain_source, "sidechain_source"),
        "stereo_link": _enum(STEREO_LINK, p.stereo_link, "stereo_link"),
        "output_stage": _enum(OUTPUT_STAGE, p.output_stage, "output_stage"),
        "output_drive": p.output_drive,
        "clip_level": p.clip_level,
    }


def encode(p: CompressorParams, legacy_curve: bool = False) -> list[float]:
    """Flatten a model to the version 2 float array (float32-exact values).

    legacy_curve=True uses export._clean_curve(p.curve, 64) exactly as the
    generated C++ header does (drops the sub-threshold part of the curve).
    """
    sv = _scalar_values(p)
    data: list[float] = [MAGIC, float(VERSION), float(LENGTH)]
    data.extend(_fin(sv[name]) for name in SCALARS)

    if p.curve:
        curve = (_clean_curve(p.curve, CURVE_POINTS) if legacy_curve
                 else _clean_curve_full(p.curve, CURVE_POINTS))
    else:
        curve = []
    curve = curve[:CURVE_POINTS]
    data.append(float(len(curve)))
    for i in range(CURVE_POINTS):
        a, b = curve[i] if i < len(curve) else (0.0, 0.0)
        data.extend((_fin(a), _fin(b)))

    taus = [(float(a), float(b)) for a, b in p.release_taus_ms]
    taus = _resample_pairs(taus, TAU_POINTS)
    data.append(float(len(taus)))
    for i in range(TAU_POINTS):
        a, b = taus[i] if i < len(taus) else (0.0, 0.0)
        data.extend((_fin(a), _fin(b)))

    filters = list(p.sidechain_filters[:FILTER_SLOTS])
    data.append(float(len(filters)))
    for i in range(FILTER_SLOTS):
        if i < len(filters):
            f = filters[i]
            data.extend((
                _enum(FILTER_KIND, f.get("kind", "highpass"), "filter kind"),
                _fin(f.get("freq_hz", 20.0)),
                _fin(f.get("q", 0.707)),
                _fin(f.get("gain_db", 0.0)),
            ))
        else:
            data.extend((0.0, 20.0, 0.707, 0.0))

    table = [float(v) for v in p.output_table] if p.output_stage == "table" else []
    if len(table) > TABLE_VALUES:
        # Resample on the normalised input axis so the range mapping is kept.
        t = np.asarray(table, dtype=np.float64)
        g = np.linspace(0.0, len(t) - 1.0, TABLE_VALUES)
        table = [float(v) for v in np.interp(g, np.arange(len(t)), t)]
    data.append(float(len(table)))
    data.append(_fin(p.output_table_range))
    for i in range(TABLE_VALUES):
        data.append(_fin(table[i]) if i < len(table) else 0.0)

    data.append(float(EXT_COUNT))
    data.append(max(0.0, _fin(p.release_lin_db_s)))

    assert len(data) == LENGTH, (len(data), LENGTH)
    return [_f32(v) for v in data]


def decode(data: list[float]) -> dict[str, Any]:
    """Inverse of encode, for tests. Raises ValueError on a bad array."""
    if len(data) < HEADER:
        raise ValueError("array too short")
    if data[0] != MAGIC:
        raise ValueError("bad magic")
    if data[1] == float(VERSION):
        length = LENGTH
    elif data[1] == float(VERSION_1):
        length = LENGTH_V1
    else:
        raise ValueError("unknown version")
    if int(data[2]) != length or len(data) < length:
        raise ValueError("bad length")
    if not all(math.isfinite(float(v)) for v in data[:length]):
        raise ValueError("non-finite value")
    out: dict[str, Any] = {"version": int(data[1]), "length": int(data[2])}
    lin = 0.0
    if length == LENGTH:
        if data[EXT_OFFSET] < 1.0 or data[EXT_OFFSET] != math.floor(data[EXT_OFFSET]):
            raise ValueError("bad extension count")
        lin = float(data[EXT_OFFSET + 1])
        if not math.isfinite(lin) or lin < 0.0:
            raise ValueError("bad release_lin_db_s")
    out["release_lin_db_s"] = lin
    scalars = {name: data[HEADER + i] for i, name in enumerate(SCALARS)}
    out["scalars"] = scalars
    enums = {"topology": TOPOLOGY, "detector": DETECTOR, "release_mode": RELEASE_MODE,
             "knee_shape": KNEE_SHAPE, "sidechain_source": SIDECHAIN_SOURCE,
             "stereo_link": STEREO_LINK, "output_stage": OUTPUT_STAGE}
    out["names"] = {k: v[int(scalars[k])] for k, v in enums.items()}

    n = int(data[CURVE_OFFSET])
    out["curve"] = [(data[CURVE_OFFSET + 1 + 2 * i], data[CURVE_OFFSET + 2 + 2 * i]) for i in range(n)]
    n = int(data[TAU_OFFSET])
    out["release_taus"] = [(data[TAU_OFFSET + 1 + 2 * i], data[TAU_OFFSET + 2 + 2 * i]) for i in range(n)]
    n = int(data[FILTER_OFFSET])
    out["filters"] = []
    for i in range(n):
        o = FILTER_OFFSET + 1 + 4 * i
        out["filters"].append({"kind": FILTER_KIND[int(data[o])], "freq_hz": data[o + 1],
                               "q": data[o + 2], "gain_db": data[o + 3]})
    n = int(data[TABLE_OFFSET])
    out["output_table_range"] = data[TABLE_OFFSET + 1]
    out["output_table"] = list(data[TABLE_OFFSET + 2: TABLE_OFFSET + 2 + n])
    return out


def node_parameters(p: CompressorParams) -> dict[str, float]:
    """Model default for every node parameter (profiles._v semantics)."""
    sv = _scalar_values(p)
    return {
        "Input": _v(p, "input_gain_db"),
        "Threshold": _v(p, "threshold_db"),
        "Ratio": _v(p, "ratio"),
        "Knee": _v(p, "knee_db"),
        "Attack": _v(p, "attack_ms"),
        "Release": _v(p, "release_ms"),
        "Makeup": _v(p, "makeup_db"),
        "Mix": _v(p, "mix"),
        "Stereo Link": sv["stereo_link"],      # node enum: max/mean/sum/independent
        "SC Source": sv["sidechain_source"],   # 0 input, 1 output, 2 external
        "SC HPF": _v(p, "sc_hpf_hz"),
        "SC LPF": _v(p, "sc_lpf_hz"),
    }


def _short(v: float) -> float:
    """Shortest decimal that round-trips to the same float32."""
    return float(str(np.float32(v)))


def write_node_json(p: CompressorParams, path: str | Path, profile: str = "clone") -> Path:
    get_profile(profile, p)  # validates the profile name
    data = encode(p)
    doc = {
        "format": "complens-node",
        "version": VERSION,
        "name": p.name,
        "profile": profile,
        "data": [_short(v) for v in data],
        "parameters": {k: _short(v) for k, v in node_parameters(p).items()},
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return path
