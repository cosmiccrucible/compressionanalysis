"""Flat float-array model format for the CompLens runtime node (version 5).

Layout (all float32 values, see docs/hise-node-design.md):

    [0] magic 7031
    [1] format version (1, 2 or 3)
    [2] total length N
    [3 .. 3+S)            scalar block, order = SCALARS
    then  curve           count, 64 x (overDb, grDb)
    then  release taus    count, 16 x (grDb, tauMs)
    then  sc filters      count, 2 x (kind, freqHz, q, gainDb)
    then  output table    count, range, 129 values   (end of version 1, 335 floats)
    then  extension block extCount, release_lin_db_s  (version 2, 337 floats)
    then  behaviours      count (0..3), default index, 3 x BLOCK_SIZE  (version 3, 537 floats)
    then  rev8 block      count, hysteresis_db, gr_dist_enabled, k2[2], k3[2], dc_hz
                                                                  (version 4, 545 floats)
    then  rev9 block      count, enabled, tolerance, seed, 9 x L, 9 x R
                                                                  (version 5, 567 floats)

Version 2 = version 1 unchanged + the extension block. Version 3 = version 2 + the
switchable-release section: up to 3 release behaviour blocks (see BLOCK_FIELDS), the
index of the default one and, in each block, its name id (fixed / auto / opto) and
measured flag. The blocks are stored in display order (measured first), the index of
a behaviour is its position, and the node's "Release Type" parameter selects it.
In a version 3 file the scalar block (release fields, attack) describes the default
behaviour, so it is also the reference for the node's Attack and Release knobs.
Version 4 = version 3 (the behaviour section is always present, count 0 for a plain model)
+ the Revision 8 block: [count (7), hysteresis_db, gr_dist_enabled, gr_dist_k2[0], k2[1],
gr_dist_k3[0], k3[1], gr_dist_dc_hz] (see GRD_FIELDS). The encoder writes the lowest version
that holds the model: 2 for a model without behaviours and without the opto release mode (so
those arrays are unchanged), 3 with behaviours, 4 when the model uses hysteresis_db > 0 or
the GR distortion (enabled or any coefficient non-zero); version 4 can be forced for any model
and then equals the version 3 array with the version, the length and the appended block
changed. The decoder also accepts versions 1 (release_lin_db_s = 0), 2 and 3 (no hysteresis,
no GR distortion).
Version 5 = version 4 + the Revision 9 (Analogue Stereo) block: [count (21), enabled, tolerance,
seed, then the nine terms of ANALOG_TERMS for channel L, then for channel R]. enabled is the
default of the node's "Analogue Stereo" parameter; the seed is informational (the core uses only
the offsets; it is stored as a float32, exact below 2**24). threshold_db and gain_db are offsets
in dB, the other terms factors (> 0). The encoder writes version 5 only when the model has
analog_offsets (so every other model is encoded exactly as before); version 5 can be forced for
a model without offsets (neutral block).
Future fields are appended and bump the version.

Stereo Link (node enum, stored in the scalar block and the "Stereo Link" node parameter):
0 max, 1 mean, 2 sum, 3 independent (STEREO_LINK). The generated SNEX / C++ headers use their
own backward compatible order 0 max, 1 mean, 2 independent, 3 sum (EXPORT_STEREO_LINK in
export.py); the two orders differ only in 2 and 3.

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
from .model import (ANALOG_DB_TERMS, ANALOG_NEUTRAL, ANALOG_TERMS, RELEASE_BEHAVIOUR_NAMES,
                    RELEASE_BLOCK_FIELDS, CompressorParams, analog_channels, behaviour_order,
                    behaviour_params, default_behaviour, gr_dist_active, opto_branch_count)
from .profiles import _v, get_profile

MAGIC = 7031.0
VERSION = 5
VERSION_4 = 4
VERSION_3 = 3
VERSION_2 = 2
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
RELEASE_MODE = ("single", "program", "dual", "auto", "opto")   # "opto" only in version 3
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
LENGTH = EXT_OFFSET + 1 + EXT_COUNT            # 337, length of a version 2 array
LENGTH_V2 = LENGTH

# Version 3: behaviour section after the version 2 extension block.
MAX_BEHAVIOURS = 3
MAX_OPTO_BRANCHES = 4
BEHAVIOUR_OFFSET = LENGTH_V2                   # [count, default, 3 x BLOCK_SIZE]
BLOCK_FIELDS = (
    "name", "measured", "attack_ms",
    "release_mode", "release_ms", "release_lin_db_s", "release_fast_ms", "release_slow_ms",
    "release_fast_fraction", "release_memory_ms", "release_auto_depth", "release_auto_curve",
    "hold_ms", "tau_count",
) + tuple(f"tau_{i}_{k}" for i in range(TAU_POINTS) for k in ("gr", "ms")) + (
    "opto_k",
) + tuple(f"opto_weight_{i}" for i in range(MAX_OPTO_BRANCHES))   + tuple(f"opto_charge_{i}" for i in range(MAX_OPTO_BRANCHES))   + tuple(f"opto_release_{i}" for i in range(MAX_OPTO_BRANCHES)) + (
    "opto_dose_k", "opto_level_k", "opto_hist_k", "opto_hist_mid", "opto_creep",
    "opto_combine", "opto_lin_db_s",
)
BLOCK_SIZE = len(BLOCK_FIELDS)                 # 66
_B = {name: i for i, name in enumerate(BLOCK_FIELDS)}
LENGTH_V3 = BEHAVIOUR_OFFSET + 2 + MAX_BEHAVIOURS * BLOCK_SIZE   # 537

# Version 4: Revision 8 block after the behaviour section.
GRD_OFFSET = LENGTH_V3
GRD_FIELDS = ("hysteresis_db", "gr_dist_enabled", "gr_dist_k2_0", "gr_dist_k2_1",
              "gr_dist_k3_0", "gr_dist_k3_1", "gr_dist_dc_hz")
GRD_COUNT = len(GRD_FIELDS)                    # 7
LENGTH_V4 = GRD_OFFSET + 1 + GRD_COUNT         # 545

# Version 5: Revision 9 block after the version 4 block.
ANALOG_OFFSET = LENGTH_V4
ANALOG_COUNT = 3 + 2 * len(ANALOG_TERMS)       # enabled, tolerance, seed, 9 x L, 9 x R = 21
LENGTH_V5 = ANALOG_OFFSET + 1 + ANALOG_COUNT   # 567

RELEASE_TYPE = "Release Type"   # discrete behaviour selector, version 3 models only
GR_DISTORTION = "GR Distortion"  # 0 / 1 toggle, version 4 models only
ANALOGUE_STEREO = "Analogue Stereo"  # 0 / 1 switch, version 5 models only
NODE_PARAMETERS = ("Input", "Threshold", "Ratio", "Knee", "Attack", "Release",
                   "Makeup", "Mix", "Stereo Link", "SC Source", "SC HPF", "SC LPF")
# Every parameter of the CompLensComp node in index order (CompLensComp.h enum Parameters).
NODE_PARAMETER_ORDER = NODE_PARAMETERS + ("Bypass", RELEASE_TYPE, GR_DISTORTION, ANALOGUE_STEREO)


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


def behaviour_label(name: str, measured: bool = True) -> str:
    """Display name of a behaviour in the Release parameter ("Fixed", "Opto (inferred)")."""
    return name.capitalize() + ("" if measured else " (inferred)")


def effective_behaviours(p: CompressorParams) -> tuple[list[tuple[str, dict[str, Any], CompressorParams]], int]:
    """([(name, block, resolved model)] in display order, default index) of a model.

    A model without release_behaviours has none, except that an opto-mode model gets one
    synthesised "opto" behaviour (the node format needs the opto fields in a block)."""
    if p.release_behaviours:
        order = behaviour_order(p)
        default = default_behaviour(p)
        out = [(n, p.release_behaviours[n], behaviour_params(p, n)) for n in order]
        return out, order.index(default)
    if p.release_mode == "opto":
        block = {f: getattr(p, f) for f in RELEASE_BLOCK_FIELDS}
        block["measured"] = True
        return [("opto", block, p)], 0
    return [], 0


def _block_floats(name: str, block: dict[str, Any], r: CompressorParams) -> list[float]:
    v = [0.0] * BLOCK_SIZE
    v[_B["name"]] = float(RELEASE_BEHAVIOUR_NAMES.index(name))
    v[_B["measured"]] = 1.0 if block.get("measured", True) else 0.0
    v[_B["attack_ms"]] = _fin(r.attack_ms)   # always the resolved attack (never 0 = inherit)
    v[_B["release_mode"]] = _enum(RELEASE_MODE, r.release_mode, "release_mode")
    for f in ("release_ms", "release_fast_ms", "release_slow_ms", "release_fast_fraction",
              "release_memory_ms", "release_auto_depth", "release_auto_curve", "hold_ms"):
        v[_B[f]] = _fin(getattr(r, f))
    v[_B["release_lin_db_s"]] = max(0.0, _fin(r.release_lin_db_s))
    taus = _resample_pairs([(float(a), float(b)) for a, b in r.release_taus_ms], TAU_POINTS)
    v[_B["tau_count"]] = float(len(taus))
    for i, (a, b) in enumerate(taus):
        v[_B[f"tau_{i}_gr"]] = _fin(a)
        v[_B[f"tau_{i}_ms"]] = _fin(b)
    if r.release_mode == "opto":
        k = opto_branch_count(r)
        if k > MAX_OPTO_BRANCHES:
            raise ValueError(f"the node format holds at most {MAX_OPTO_BRANCHES} opto branches")
        v[_B["opto_k"]] = float(k)
        for i in range(k):
            v[_B[f"opto_weight_{i}"]] = _fin(r.opto_weights[i])
            v[_B[f"opto_charge_{i}"]] = _fin(r.opto_charge_ms[i])
            v[_B[f"opto_release_{i}"]] = _fin(r.opto_release_ms[i])
        v[_B["opto_dose_k"]] = _fin(r.opto_dose_k)
        v[_B["opto_level_k"]] = _fin(r.opto_level_k)
        v[_B["opto_hist_k"]] = _fin(r.opto_hist_k)
        v[_B["opto_hist_mid"]] = 1.0 if r.opto_hist_mid else 0.0
        v[_B["opto_creep"]] = _fin(r.opto_creep)
        v[_B["opto_combine"]] = 1.0 if r.opto_combine == "max" else 0.0
        v[_B["opto_lin_db_s"]] = _fin(r.opto_lin_db_s)
    return v


def needs_v4(p: CompressorParams) -> bool:
    """True when the model uses hysteresis_db or the GR distortion (so only version 4 holds it)."""
    return p.hysteresis_db > 0.0 or bool(p.gr_dist_enabled) or gr_dist_active(p)


def needs_v5(p: CompressorParams) -> bool:
    """True when the model has Analogue Stereo offsets (so only version 5 holds them)."""
    return bool(p.analog_offsets)


def encode(p: CompressorParams, legacy_curve: bool = False,
           version: int | None = None) -> list[float]:
    """Flatten a model to the float array (float32-exact values).

    version None = the lowest version that holds the model: 2 for a model without release
    behaviours, without the opto release mode and without hysteresis / GR distortion (the array
    is then exactly the version 2 one), 3 with release behaviours, 4 when hysteresis_db > 0 or
    the GR distortion is used, 5 when the model has analog_offsets. 3, 4 and 5 can be forced (5 for
    any model); a lower version raises for a model that needs a later one.
    The scalar block (and the taus / lin release fields) describe the default behaviour.

    legacy_curve=True uses export._clean_curve(p.curve, 64) exactly as the
    generated C++ header does (drops the sub-threshold part of the curve).
    """
    beh, default_idx = effective_behaviours(p)
    if len(beh) > MAX_BEHAVIOURS:
        raise ValueError(f"the node format holds at most {MAX_BEHAVIOURS} behaviours")
    if version is None:
        version = 5 if needs_v5(p) else (4 if needs_v4(p) else (3 if beh else 2))
    if version not in (2, 3, 4, 5):
        raise ValueError("encode writes version 2, 3, 4 or 5")
    if beh and version == 2:
        raise ValueError("release behaviours and the opto release mode need version 3")
    if version < 4 and needs_v4(p):
        raise ValueError("hysteresis_db and the GR distortion need version 4")
    if version < 5 and needs_v5(p):
        raise ValueError("analog_offsets need version 5")
    top = beh[default_idx][2] if beh else p     # release fields of the default behaviour
    length = {2: LENGTH_V2, 3: LENGTH_V3, 4: LENGTH_V4, 5: LENGTH_V5}[version]
    sv = _scalar_values(top)
    data: list[float] = [MAGIC, float(version), float(length)]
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

    taus = [(float(a), float(b)) for a, b in top.release_taus_ms]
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
    data.append(max(0.0, _fin(top.release_lin_db_s)))

    if version >= 3:
        data.append(float(len(beh)))
        data.append(float(default_idx))
        for name, block, r in beh:
            data.extend(_block_floats(name, block, r))
        data.extend([0.0] * ((MAX_BEHAVIOURS - len(beh)) * BLOCK_SIZE))

    if version >= 4:
        k2 = [float(v) for v in p.gr_dist_k2[:2]] + [0.0, 0.0]
        k3 = [float(v) for v in p.gr_dist_k3[:2]] + [0.0, 0.0]
        data.append(float(GRD_COUNT))
        data.extend((max(0.0, _fin(p.hysteresis_db)), 1.0 if p.gr_dist_enabled else 0.0,
                     _fin(k2[0]), _fin(k2[1]), _fin(k3[0]), _fin(k3[1]),
                     max(0.0, _fin(p.gr_dist_dc_hz))))

    if version == 5:
        chans = analog_channels(p) or [dict(ANALOG_NEUTRAL), dict(ANALOG_NEUTRAL)]
        data.append(float(ANALOG_COUNT))
        data.extend((1.0 if p.analog_stereo else 0.0, max(0.0, _fin(p.analog_tolerance)),
                     float(max(0, int(p.analog_seed)))))
        for terms in chans:
            data.extend(_fin(terms[k]) for k in ANALOG_TERMS)

    assert len(data) == length, (len(data), length)
    return [_f32(v) for v in data]


def decode(data: list[float]) -> dict[str, Any]:
    """Inverse of encode, for tests. Raises ValueError on a bad array."""
    if len(data) < HEADER:
        raise ValueError("array too short")
    if data[0] != MAGIC:
        raise ValueError("bad magic")
    if data[1] == float(VERSION):
        length = LENGTH_V5
    elif data[1] == float(VERSION_4):
        length = LENGTH_V4
    elif data[1] == float(VERSION_3):
        length = LENGTH_V3
    elif data[1] == float(VERSION_2):
        length = LENGTH_V2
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
    if length >= LENGTH_V2:
        if data[EXT_OFFSET] < 1.0 or data[EXT_OFFSET] != math.floor(data[EXT_OFFSET]):
            raise ValueError("bad extension count")
        lin = float(data[EXT_OFFSET + 1])
        if not math.isfinite(lin) or lin < 0.0:
            raise ValueError("bad release_lin_db_s")
    out["release_lin_db_s"] = lin
    scalars = {name: data[HEADER + i] for i, name in enumerate(SCALARS)}
    out["scalars"] = scalars
    if not (0.0 <= scalars["release_mode"] <= (4.0 if length >= LENGTH_V3 else 3.0)) \
            or scalars["release_mode"] != math.floor(scalars["release_mode"]):
        raise ValueError("bad release_mode")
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
    out["behaviours"] = []
    out["default_behaviour"] = 0
    if length >= LENGTH_V3:
        _decode_behaviours(data, out)
    out["hysteresis_db"] = 0.0
    out["gr_dist"] = {"enabled": False, "k2": [0.0, 0.0], "k3": [0.0, 0.0], "dc_hz": 5.0}
    if length >= LENGTH_V4:
        _decode_rev8(data, out)
    out["analog"] = {"enabled": False, "tolerance": 0.0, "seed": 0, "offsets": {}}
    if length == LENGTH_V5:
        _decode_rev9(data, out)
    return out


def _decode_rev9(data: list[float], out: dict[str, Any]) -> None:
    o = ANALOG_OFFSET
    if data[o] < ANALOG_COUNT or data[o] != math.floor(data[o]):
        raise ValueError("bad revision 9 count")
    if not _is_int(data[o + 1], 0, 1):
        raise ValueError("bad analog enabled flag")
    tol, seed = float(data[o + 2]), float(data[o + 3])
    if tol < 0.0:
        raise ValueError("negative analog tolerance")
    if seed < 0.0 or seed != math.floor(seed):
        raise ValueError("bad analog seed")
    offsets: dict[str, dict[str, float]] = {}
    for s, side in enumerate(("L", "R")):
        terms = {k: float(data[o + 4 + s * len(ANALOG_TERMS) + i]) for i, k in enumerate(ANALOG_TERMS)}
        for k, v in terms.items():
            if k not in ANALOG_DB_TERMS and not v > 0.0:
                raise ValueError(f"analog term {k} must be > 0")
        offsets[side] = terms
    out["analog"] = {"enabled": bool(data[o + 1]), "tolerance": tol, "seed": int(seed),
                     "offsets": offsets}


def _decode_rev8(data: list[float], out: dict[str, Any]) -> None:
    if data[GRD_OFFSET] < GRD_COUNT or data[GRD_OFFSET] != math.floor(data[GRD_OFFSET]):
        raise ValueError("bad revision 8 count")
    v = {n: float(data[GRD_OFFSET + 1 + i]) for i, n in enumerate(GRD_FIELDS)}
    if v["hysteresis_db"] < 0.0:
        raise ValueError("negative hysteresis_db")
    if not _is_int(v["gr_dist_enabled"], 0, 1):
        raise ValueError("bad gr_dist_enabled")
    if v["gr_dist_dc_hz"] < 0.0:
        raise ValueError("negative gr_dist_dc_hz")
    out["hysteresis_db"] = v["hysteresis_db"]
    out["gr_dist"] = {"enabled": bool(v["gr_dist_enabled"]),
                      "k2": [v["gr_dist_k2_0"], v["gr_dist_k2_1"]],
                      "k3": [v["gr_dist_k3_0"], v["gr_dist_k3_1"]],
                      "dc_hz": v["gr_dist_dc_hz"]}


def _is_int(v: float, lo: int, hi: int) -> bool:
    return lo <= v <= hi and v == math.floor(v)


def _decode_behaviours(data: list[float], out: dict[str, Any]) -> None:
    count = data[BEHAVIOUR_OFFSET]
    default = data[BEHAVIOUR_OFFSET + 1]
    if not _is_int(count, 0, MAX_BEHAVIOURS):
        raise ValueError("bad behaviour count")
    count = int(count)
    if not _is_int(default, 0, max(count - 1, 0)):
        raise ValueError("bad default behaviour")
    out["default_behaviour"] = int(default)
    if count == 0 and out["scalars"]["release_mode"] == 4.0:
        raise ValueError("release_mode opto without a behaviour block")
    seen: set[int] = set()
    for b in range(count):
        o = BEHAVIOUR_OFFSET + 2 + b * BLOCK_SIZE
        v = {name: data[o + i] for name, i in _B.items()}
        if not _is_int(v["name"], 0, len(RELEASE_BEHAVIOUR_NAMES) - 1) or int(v["name"]) in seen:
            raise ValueError("bad behaviour name")
        seen.add(int(v["name"]))
        if not _is_int(v["measured"], 0, 1) or not _is_int(v["opto_hist_mid"], 0, 1) \
                or not _is_int(v["opto_combine"], 0, 1):
            raise ValueError("bad behaviour flag")
        if not _is_int(v["release_mode"], 0, 4) or not _is_int(v["tau_count"], 0, TAU_POINTS) \
                or not _is_int(v["opto_k"], 0, MAX_OPTO_BRANCHES):
            raise ValueError("bad behaviour enum or count")
        for f in ("attack_ms", "release_lin_db_s", "release_ms", "hold_ms", "opto_dose_k",
                  "opto_level_k", "opto_hist_k", "opto_creep", "opto_lin_db_s"):
            if v[f] < 0.0:
                raise ValueError(f"negative {f}")
        mode = int(v["release_mode"])
        k = int(v["opto_k"])
        if mode == 4:
            if k < 1:
                raise ValueError("opto behaviour without branches")
            if k < 2 and (v["opto_dose_k"] > 0 or v["opto_hist_k"] > 0 or v["opto_hist_mid"] > 0
                          or v["opto_lin_db_s"] > 0):
                raise ValueError("opto refinements need at least two branches")
        d: dict[str, Any] = {
            "name": RELEASE_BEHAVIOUR_NAMES[int(v["name"])], "measured": bool(v["measured"]),
            "attack_ms": v["attack_ms"], "release_mode": RELEASE_MODE[mode],
            "release_taus": [(v[f"tau_{i}_gr"], v[f"tau_{i}_ms"]) for i in range(int(v["tau_count"]))],
        }
        for f in ("release_ms", "release_lin_db_s", "release_fast_ms", "release_slow_ms",
                  "release_fast_fraction", "release_memory_ms", "release_auto_depth",
                  "release_auto_curve", "hold_ms"):
            d[f] = v[f]
        if mode == 4:
            d["opto"] = {
                "weights": [v[f"opto_weight_{i}"] for i in range(k)],
                "charge_ms": [v[f"opto_charge_{i}"] for i in range(k)],
                "release_ms": [v[f"opto_release_{i}"] for i in range(k)],
                "dose_k": v["opto_dose_k"], "level_k": v["opto_level_k"],
                "hist_k": v["opto_hist_k"], "hist_mid": bool(v["opto_hist_mid"]),
                "creep": v["opto_creep"], "combine": "max" if v["opto_combine"] else "sum",
                "lin_db_s": v["opto_lin_db_s"],
            }
        out["behaviours"].append(d)


def node_parameters(p: CompressorParams) -> dict[str, float]:
    """Model default for every node parameter (profiles._v semantics)."""
    sv = _scalar_values(p)
    beh, default_idx = effective_behaviours(p)
    if beh:
        p = beh[default_idx][2]     # knob defaults describe the default behaviour
    out = {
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
    if beh:
        out[RELEASE_TYPE] = float(default_idx)   # index into the behaviours (display order)
    if needs_v4(p):
        out[GR_DISTORTION] = 1.0 if p.gr_dist_enabled else 0.0
    if needs_v5(p):
        out[ANALOGUE_STEREO] = 1.0 if p.analog_stereo else 0.0
    return out


def _short(v: float) -> float:
    """Shortest decimal that round-trips to the same float32."""
    return float(str(np.float32(v)))


def write_node_json(p: CompressorParams, path: str | Path, profile: str = "clone") -> Path:
    get_profile(profile, p)  # validates the profile name
    data = encode(p)
    doc: dict[str, Any] = {
        "format": "complens-node",
        "version": int(data[1]),
        "name": p.name,
        "profile": profile,
        "data": [_short(v) for v in data],
        "parameters": {k: _short(v) for k, v in node_parameters(p).items()},
    }
    beh, default_idx = effective_behaviours(p)
    if beh:
        doc["release"] = {
            "parameter": RELEASE_TYPE,
            "default": default_idx,
            "behaviours": [{"name": n, "label": behaviour_label(n, bool(b.get("measured", True))),
                            "measured": bool(b.get("measured", True)),
                            "source": str(b.get("source", ""))} for n, b, _ in beh],
        }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return path
