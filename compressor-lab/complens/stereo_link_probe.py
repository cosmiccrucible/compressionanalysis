"""Stereo link probe and classifier (Revision 8).

Spec: docs/wizard-design.md, "Revision 8", Measurement. Question answered: how does the unit link
its two detectors: ``max`` (the louder channel), ``mean`` (RMS of the channel detector values),
``sum`` (their sum) or ``independent`` (not at all)?

Probe (2 channels). Channel A is the "main" channel at the reference level (about ``gr_db`` = 10 dB
of gain reduction, planned from the reference model's static curve and detector through
``LevelPlanner``); channel B is stepped relative to it: silent (-inf), -12, -6, -3 and 0 dB.
Each step lasts ``cell_s`` (5 s). The sweep is run twice, correlated (both channels carry the same
1 kHz tone, in phase) and uncorrelated (B carries a different tone, 1.25 kHz), and then mirrored
(R is the main channel, L is stepped). ``rest_s`` of silence separates the four sweeps. While B is
silent a quiet pilot tone (2.5 kHz, 40 dB below the reference level) is played on it, which
measures its gain. A reference segment at the start (every tone, both channels, 40 dB below the
reference level, far below the threshold) gives each channel's rested gain per tone. About 2 min.

Analysis (``analyze_stereo_link``): per cell and channel, the gain at the channel's own tone by
narrow-band demodulation (Hann window, last ``window_s`` of the cell), minus the rested gain of the
same tone = the channel's GR. Classification: for each candidate link the per-channel GR is predicted by rendering the reference
model with that ``stereo_link`` through ``UniversalCompressor`` on the probe itself
(``simulate_links``) and averaging its GR over the same window, as the model does it:

* max          GR of the larger detector value, on both channels
* mean         GR of sqrt((dA^2 + dB^2) / 2) on both channels
* sum          GR of dA + dB on both channels
* independent  each channel its own detector value

Each candidate gets one free offset (mean of predicted minus measured GR, reported in ``offsets``) so
a reference that is slightly off in threshold or ratio does not decide: the link is told by the
pattern over the cells. ``predicted`` can be passed to ``analyze_aligned`` to reuse simulations.
A take where a reference-segment tone is missing (more than ``GAIN_TOL_DB`` = 30 dB from the played
level) is returned as ``valid: false`` and no link is claimed.

The error of a candidate is the offset-free rms over all cells and channels of predicted minus
measured GR (dB). The best (smallest) is the detected link; ``margin_db`` is the second best minus
the best, and ``confidence`` = 1 - best / second. The result is ``ambiguous`` when the margin is below
max(``MARGIN_FLOOR_DB``, ``MARGIN_SE_FACTOR`` x the pooled cell SE): the SE of a cell's GR comes
from the scatter of ``N_SUB`` sub-windows of its analysis window, pooled (rms) over cells and
channels; margin, SE and threshold are all reported. The classification is given for all cells and
for the correlated and the uncorrelated cells alone (the silent-B cells belong to both). The model's
links act on detector values, so correlation does not enter the prediction; ``correlation_effect_db``
reports how much the measured GR changes between correlated and uncorrelated at the same level
(about 0 for a link that works on detector values, large for one that sums audio before the detector).

Wiring checks (``valid: false`` with a reason starting "wiring:"): in the reference segment the two
channels' gains at each tone agree within ``CHANNEL_MATCH_DB``; in the silent-B cells B's recording at
the main tone is at least ``CROSSTALK_MIN_DB`` below A's (a duplicated channel) and B's pilot is
present; in the uncorrelated cells each channel's own tone beats the other tone by ``OWN_TONE_MIN_DB``
(L and R swapped).

Limits: the prediction is the reference model rendered with each link, so a unit whose topology,
detector or memory differs from the reference model differs from every candidate in the same way
only to first order (the free offset absorbs a constant GR error, not a different pattern): a
feedback unit read with a feedforward reference can be misread, and the margin may not show it.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .audio import read_wav, write_wav
from .distortion_probe import Aligned, align
from .dynamics_probe import LevelPlanner
from .model import CompressorParams

KIND = "complens_probe"
PROBE_TYPE = "stereo_link"
VERSION = 1

MAX_DURATION_S = 180.0
CANDIDATES = ("max", "mean", "sum", "independent")
MARGIN_FLOOR_DB = 0.5          # ambiguous below max(this, MARGIN_SE_FACTOR * pooled cell SE)
MARGIN_SE_FACTOR = 3.0
N_SUB = 4                      # sub-windows of a cell window, for the scatter (SE) of a cell's GR
CROSSTALK_MIN_DB = 20.0        # wiring: silent-B cell, B's recording at the main tone this far below A's
CHANNEL_MATCH_DB = 12.0        # wiring: the two channels' gains at the reference tones agree within this
OWN_TONE_MIN_DB = 10.0         # wiring: uncorrelated cell, a channel's own tone beats the other tone by this
GAIN_TOL_DB = 30.0             # presence gate: every reference tone within +-this of unity gain
MIN_REF_GR_DB = 3.0            # main-channel GR below this: the classification is weak
REL_DB = (None, -12.0, -6.0, -3.0, 0.0)    # channel B relative to A; None = silent (-inf)


@dataclass
class StereoLinkConfig:
    sample_rate: int = 48000
    tone_hz: float = 1000.0
    other_hz: float = 1250.0          # uncorrelated tone
    pilot_hz: float = 2500.0
    gr_db: float = 10.0
    rel_db: tuple[Optional[float], ...] = REL_DB
    cell_s: float = 5.0
    rest_s: float = 6.0
    ref_s: float = 2.0
    ref_below_db: float = 40.0        # reference and pilot tones: this far below the reference level
    window_s: float = 1.0             # analysis window at the end of a cell
    ramp_s: float = 0.02
    lead_in_s: float = 1.0
    tail_s: float = 1.0
    max_level_db: float = -4.0        # sine RMS


def _amp(level_db: float) -> float:
    return 10.0 ** (level_db / 20.0) * math.sqrt(2.0)


def sweep_order() -> list[tuple[str, str]]:
    """(main channel, coherence) of the four sweeps: A corr, A uncorr, then mirrored."""
    return [("L", "corr"), ("L", "uncorr"), ("R", "corr"), ("R", "uncorr")]


def build_stereo_link_probe(params: CompressorParams, cfg: Optional[StereoLinkConfig] = None,
                            markers: bool = False) -> tuple[np.ndarray, dict[str, Any]]:
    """(stereo float array (n, 2), manifest). ``markers`` adds the alignment clicks."""
    cfg = cfg or StereoLinkConfig()
    sr = int(cfg.sample_rate)
    pl = LevelPlanner(params, sr, cfg.tone_hz, channels=1)
    l_ref, achieved = pl.level_for_depth(cfg.gr_db)
    warnings: list[str] = []
    if l_ref > cfg.max_level_db:
        warnings.append(f"reference level {l_ref:.1f} dBFS above {cfg.max_level_db:g}; reduced "
                        f"(about {pl.gr_at(cfg.max_level_db):.1f} dB of GR)")
        l_ref = cfg.max_level_db
        achieved = pl.gr_at(l_ref)
    elif achieved < cfg.gr_db - 1.0:
        warnings.append(f"only {achieved:.1f} dB of GR reachable (wanted {cfg.gr_db:g})")
    l_ref = round(l_ref, 3)
    l_low = round(l_ref - cfg.ref_below_db, 3)       # reference / pilot tone level
    ramp = max(2, int(round(cfg.ramp_s * sr)))
    w = 0.5 - 0.5 * np.cos(np.pi * np.arange(ramp) / ramp)
    f1, f2, fp = cfg.tone_hz, cfg.other_hz, cfg.pilot_hz
    low3 = round(l_low - 3.0, 3)
    # items: lead-in, reference, the cells with the rests between sweeps, tail. A channel's tone
    # fades in / out only where its tone set differs from the neighbouring item's (the main
    # channel keeps playing across the cells of a sweep, with a continuous phase).
    Chans = dict[str, list[tuple[float, float]]]
    items: list[dict[str, Any]] = [
        {"kind": "lead_in", "sec": cfg.lead_in_s, "chans": {}, "extra": {}},
        {"kind": "stereo_ref", "sec": cfg.ref_s,
         "chans": {c: [(f, low3) for f in (f1, f2, fp)] for c in ("L", "R")},
         "extra": {"tones": [{"channel": c, "freq_hz": f, "level_db": low3}
                             for c in (0, 1) for f in (f1, f2, fp)]}}]
    cell_i = 0
    sweeps = sweep_order()
    for si, (main, coh) in enumerate(sweeps):
        other = "R" if main == "L" else "L"
        for rel in cfg.rel_db:
            chans: Chans = {main: [(f1, l_ref)]}
            tones = [{"channel": 0 if main == "L" else 1, "freq_hz": f1, "level_db": l_ref,
                      "role": "main"}]
            if rel is None:
                chans[other] = [(fp, l_low)]
                tones.append({"channel": 0 if other == "L" else 1, "freq_hz": fp,
                              "level_db": l_low, "role": "pilot"})
            else:
                f_o = f1 if coh == "corr" else f2
                lv = round(l_ref + rel, 3)
                chans[other] = [(f_o, lv)]
                tones.append({"channel": 0 if other == "L" else 1, "freq_hz": f_o, "level_db": lv,
                              "role": "other"})
            items.append({"kind": "stereo_cell", "sec": cfg.cell_s, "chans": chans,
                          "extra": dict(cell=cell_i, sweep=si, main=main, coherence=coh,
                                        rel_db=rel, silent=rel is None, tones=tones)})
            cell_i += 1
        if si < len(sweeps) - 1:
            items.append({"kind": "rest", "sec": cfg.rest_s, "chans": {}, "extra": {}})
    items.append({"kind": "tail", "sec": cfg.tail_s, "chans": {}, "extra": {}})

    parts: list[np.ndarray] = []
    segs: list[dict[str, Any]] = []
    pos = 0
    for ii, it in enumerate(items):
        n = int(round(it["sec"] * sr))
        t = (pos + np.arange(n)) / sr           # one global clock: tones keep their phase
        x = np.zeros((n, 2))
        for ci, name in enumerate(("L", "R")):
            spec = it["chans"].get(name, [])
            prev_spec = items[ii - 1]["chans"].get(name, []) if ii > 0 else []
            next_spec = items[ii + 1]["chans"].get(name, []) if ii + 1 < len(items) else []
            for f, lv in spec:
                x[:, ci] += _amp(lv) * np.sin(2.0 * np.pi * f * t)
            if spec and spec != prev_spec:
                x[:ramp, ci] *= w
            if spec and spec != next_spec:
                x[-ramp:, ci] *= w[::-1]
        segs.append({"id": f"{it['kind']}_{len(segs):03d}", "kind": it["kind"],
                     "start": round(pos / sr, 9), "duration": round(n / sr, 9), **it["extra"]})
        parts.append(x)
        pos += n
    audio = np.concatenate(parts, axis=0)
    manifest: dict[str, Any] = {
        "version": 1, "kind": KIND, "probe_type": PROBE_TYPE, "sample_rate": sr, "channels": 2,
        "duration": round(audio.shape[0] / sr, 6), "lead_in_s": cfg.lead_in_s, "segments": segs,
        "plan": {"threshold_db": params.threshold_db, "ratio": params.ratio,
                 "reference_level_db": l_ref, "low_level_db": l_low,
                 "predicted_gr_db": round(achieved, 3), "warnings": warnings},
        "config": {"tone_hz": f1, "other_hz": f2, "pilot_hz": fp, "cell_s": cfg.cell_s,
                   "rest_s": cfg.rest_s, "window_s": cfg.window_s, "ramp_s": cfg.ramp_s,
                   "rel_db": list(cfg.rel_db), "candidates": list(CANDIDATES)},
        "stereo_link": {"version": VERSION},
    }
    if markers:
        from .markers import add_markers
        audio, manifest = add_markers(audio, manifest, sr)
    manifest["peak_dbfs"] = round(20.0 * math.log10(max(float(np.max(np.abs(audio))), 1e-12)), 3)
    return audio, manifest


def write_stereo_link_probe(out_dir: str | Path, params: CompressorParams,
                            cfg: Optional[StereoLinkConfig] = None, markers: bool = True,
                            bit_depth: int = 32) -> tuple[Path, Path, dict[str, Any]]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    audio, man = build_stereo_link_probe(params, cfg, markers=markers)
    if man["duration"] > MAX_DURATION_S:
        raise ValueError(f"stereo link probe is {man['duration']:.1f} s, over {MAX_DURATION_S:g} s")
    wav, js = out / "probe.wav", out / "probe.json"
    write_wav(wav, audio, man["sample_rate"], bit_depth=bit_depth)
    js.write_text(json.dumps(man, indent=2), encoding="utf-8")
    return wav, js, man


# ---------------------------------------------------------------------------
# measurement
# ---------------------------------------------------------------------------

def tone_db(x: np.ndarray, f: float, sr: int) -> float:
    """RMS level (dB) of the tone at f in x (Hann-windowed single-bin projection)."""
    n = x.size
    w = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)
    c = 2.0 * np.sum(w * x * np.exp(-2j * np.pi * f * np.arange(n) / sr)) / np.sum(w)
    return float(20.0 * math.log10(max(abs(c) / math.sqrt(2.0), 1e-12)))


def align_channels(probe_path: str | Path, recorded_path: str | Path,
                   manifest: dict[str, Any]) -> list[Aligned]:
    """One ``Aligned`` per channel, all with the alignment (and latency) found on channel 0."""
    al0 = align(probe_path, recorded_path, manifest, first_kind="stereo_ref")
    probe, _ = read_wav(probe_path)
    rec, _ = read_wav(recorded_path)
    if probe.shape[1] < 2 or rec.shape[1] < 2:
        raise ValueError("the stereo link probe and its recording need two channels")
    n = al0.probe.size
    al1 = Aligned(probe[:n, 1], rec[:, 1], al0.sr, al0.delay_at, al0.scale, al0.markers)
    return [al0, al1]


def aligned_from_arrays(probe: np.ndarray, rec: np.ndarray, sr: int, delay: float = 0.0
                        ) -> list[Aligned]:
    """Per-channel ``Aligned`` from arrays (no marker search; a fixed ``delay`` in samples)."""
    return [Aligned(probe[:, c], rec[:, c], sr, lambda p, d=delay: d, 1.0, None) for c in (0, 1)]


def cell_window(seg: dict[str, Any], sr: int, win_s: float) -> tuple[int, int]:
    """Sample range of the analysis window at the end of a cell (probe time)."""
    end = int(round((seg["start"] + seg["duration"] - 0.1) * sr))
    return end - int(round(win_s * sr)), end


def measure_cells(als: list[Aligned], manifest: dict[str, Any]) -> dict[str, Any]:
    """Per cell and channel: the GR (dB) at the channel's tone, relative to its rested gain.

    Presence gate: at the reference segment every tone on both channels must come back within
    ``GAIN_TOL_DB`` of the played level; otherwise ``missing`` lists the (channel, tone) pairs and
    the caller reports the take as invalid."""
    sr = als[0].sr
    win_s = float(manifest["config"]["window_s"])
    wiring: list[str] = []
    ref = next(s for s in manifest["segments"] if s["kind"] == "stereo_ref")
    a = int(round((ref["start"] + 0.5) * sr))
    b = int(round((ref["start"] + ref["duration"] - 0.1) * sr))
    cfg = manifest["config"]
    rest: dict[tuple[int, float], float] = {}
    missing: list[str] = []
    for c in (0, 1):
        for f in (cfg["tone_hz"], cfg["other_hz"], cfg["pilot_hz"]):
            g = tone_db(als[c].window(a, b), f, sr) - tone_db(als[c].probe[a:b], f, sr)
            rest[(c, f)] = g
            if not math.isfinite(g) or abs(g) > GAIN_TOL_DB:
                missing.append(f"{'LR'[c]} channel {f:g} Hz tone is {g:+.1f} dB relative to the probe")
    if not missing:
        for f in (cfg["tone_hz"], cfg["other_hz"], cfg["pilot_hz"]):
            d = rest[(0, f)] - rest[(1, f)]
            if abs(d) > CHANNEL_MATCH_DB:
                wiring.append(f"the L and R gains at {f:g} Hz differ by {d:+.1f} dB in the reference "
                              f"segment (allowed {CHANNEL_MATCH_DB:g} dB): a channel is dead, attenuated "
                              "or mixed with the other")
    cells = []
    for s in manifest["segments"]:
        if s["kind"] != "stereo_cell":
            continue
        a, b = cell_window(s, sr, win_s)
        gr = [None, None]
        se = [None, None]
        edges = np.linspace(a, b, N_SUB + 1).astype(int)
        for t in s["tones"]:
            c = int(t["channel"])
            f = t["freq_hz"]
            g = tone_db(als[c].window(a, b), f, sr) - tone_db(als[c].probe[a:b], f, sr)
            gr[c] = rest[(c, f)] - g
            sub = [rest[(c, f)] - (tone_db(als[c].window(int(u), int(v)), f, sr)
                                   - tone_db(als[c].probe[int(u):int(v)], f, sr))
                   for u, v in zip(edges[:-1], edges[1:])]
            se[c] = float(np.std(sub, ddof=1) / math.sqrt(N_SUB))
        if not missing:
            m = 0 if s["main"] == "L" else 1
            o = 1 - m
            if s["silent"]:
                ra = tone_db(als[m].window(a, b), cfg["tone_hz"], sr)
                rb = tone_db(als[o].window(a, b), cfg["tone_hz"], sr)
                if ra - rb < CROSSTALK_MIN_DB:
                    wiring.append(f"cell {s['cell']}: the {'LR'[o]} recording holds the {'LR'[m]} tone only "
                                  f"{ra - rb:.1f} dB down (need {CROSSTALK_MIN_DB:g} dB): the channels "
                                  "are connected to the same source or heavily mixed")
                pg = tone_db(als[o].window(a, b), cfg["pilot_hz"], sr) - tone_db(als[o].probe[a:b], cfg["pilot_hz"], sr)
                if not math.isfinite(pg) or abs(pg) > GAIN_TOL_DB:
                    wiring.append(f"cell {s['cell']}: the {'LR'[o]} pilot tone is {pg:+.1f} dB relative to "
                                  "the probe (dead or disconnected channel)")
            elif s["coherence"] == "uncorr":
                for c in (0, 1):
                    own = next(t["freq_hz"] for t in s["tones"] if int(t["channel"]) == c)
                    oth = next(t["freq_hz"] for t in s["tones"] if int(t["channel"]) != c)
                    d = tone_db(als[c].window(a, b), own, sr) - tone_db(als[c].window(a, b), oth, sr)
                    if d < OWN_TONE_MIN_DB:
                        wiring.append(f"cell {s['cell']}: the {'LR'[c]} recording holds its own {own:g} Hz "
                                      f"tone only {d:+.1f} dB above the other channel's {oth:g} Hz tone "
                                      f"(need {OWN_TONE_MIN_DB:g} dB): left and right are swapped or mixed")
        cells.append({"cell": s["cell"], "sweep": s["sweep"], "main": s["main"],
                      "coherence": s["coherence"], "rel_db": s["rel_db"], "silent": s["silent"],
                      "gr_db": gr, "gr_se_db": se, "tones": s["tones"]})
    return {"cells": cells, "missing": missing, "wiring": wiring,
            "rested_gain_db": {f"{c}:{f:g}": v for (c, f), v in rest.items()}}


# ---------------------------------------------------------------------------
# prediction and classification
# ---------------------------------------------------------------------------

def simulate_links(audio: np.ndarray, manifest: dict[str, Any], model: CompressorParams,
                   sample_rate: Optional[int] = None) -> dict[str, np.ndarray]:
    """Per candidate link, the reference model's GR (dB) per cell and channel, array (cells, 2).

    The reference model (topology, detector, sidechain filters, release, curve) is rendered on the
    probe itself with each ``stereo_link`` through ``UniversalCompressor`` and its GR is averaged
    over the cell's analysis window. Cost: four renders of the probe; the result depends only on the
    model and the probe, so it can be computed once and passed to ``analyze_aligned``."""
    import dataclasses
    from .model import UniversalCompressor
    sr = int(sample_rate or manifest["sample_rate"])
    win_s = float(manifest["config"]["window_s"])
    cells = [s for s in manifest["segments"] if s["kind"] == "stereo_cell"]
    out: dict[str, np.ndarray] = {}
    for link in CANDIDATES:
        m = dataclasses.replace(model, stereo_link=link)
        _, gr = UniversalCompressor(m, sr, 2).process(audio, record_gr=True)
        arr = np.zeros((len(cells), 2))
        for i, seg in enumerate(cells):
            a, b = cell_window(seg, sr, win_s)
            arr[i] = np.mean(gr[a:b, :2], axis=0)
        out[link] = arr
    return out


def classify(cells: list[dict[str, Any]], preds: dict[str, np.ndarray],
             subset: Optional[str] = None) -> dict[str, Any]:
    """Shape errors per candidate over the cells of ``subset`` (None = all, or a coherence name; the
    silent-B cells belong to every subset).

    Each candidate gets one free offset: the mean of (predicted - measured) over the cells and
    channels is removed before the rms, so a reference that is a little off in threshold, ratio or
    detector (a constant GR error) does not decide; the link is told by the pattern of GR over the
    cells. ``offsets`` are those means. ``errors`` are the offset-free rms values (``raw_errors``
    without the offset). ``margin_db`` = second best - best, ``confidence`` = 1 - best / second;
    ``ambiguous`` when the margin is below max(``MARGIN_FLOOR_DB``, ``MARGIN_SE_FACTOR`` x ``se_db``),
    ``se_db`` the pooled (rms) SE of the cells' measured GR (from ``gr_se_db``; 0 when absent)."""
    idx = [i for i, c in enumerate(cells) if subset is None or c["silent"] or c["coherence"] == subset]
    meas = np.array([[np.nan if v is None else v for v in cells[i]["gr_db"]] for i in idx])
    err, raw, off = {}, {}, {}
    for k in CANDIDATES:
        r = (preds[k][idx] - meas).reshape(-1)
        r = r[np.isfinite(r)]
        off[k] = float(np.mean(r)) if r.size else float("nan")
        err[k] = float(np.sqrt(np.mean((r - off[k]) ** 2))) if r.size else float("inf")
        raw[k] = float(np.sqrt(np.mean(r ** 2))) if r.size else float("inf")
    ses = np.array([[np.nan if v is None else v for v in cells[i].get("gr_se_db", [None, None])]
                    for i in idx], dtype=float)
    ses = ses[np.isfinite(ses)]
    se_db = float(np.sqrt(np.mean(ses ** 2))) if ses.size else 0.0
    threshold = max(MARGIN_FLOOR_DB, MARGIN_SE_FACTOR * se_db)
    order = sorted(CANDIDATES, key=lambda k: err[k])
    best, second = order[0], order[1]
    margin = err[second] - err[best]
    conf = 1.0 - err[best] / err[second] if err[second] > 0 and math.isfinite(err[second]) else 0.0
    return {"best": best, "second": second, "errors": err, "raw_errors": raw, "offsets": off,
            "margin_db": float(margin), "se_db": se_db, "margin_threshold_db": float(threshold),
            "confidence": float(conf), "ambiguous": bool(margin < threshold), "n_cells": len(idx)}


def correlation_effect(cells: list[dict[str, Any]]) -> Optional[float]:
    """Largest GR change between the correlated and the uncorrelated cell at the same main channel
    and relative level (dB), or None."""
    by = {(c["main"], c["rel_db"], c["coherence"]): c for c in cells if not c["silent"]}
    worst = None
    for (m, rel, coh), c in by.items():
        if coh != "corr":
            continue
        u = by.get((m, rel, "uncorr"))
        if u is None:
            continue
        d = max(abs(c["gr_db"][i] - u["gr_db"][i]) for i in (0, 1)
                if c["gr_db"][i] is not None and u["gr_db"][i] is not None)
        worst = d if worst is None else max(worst, d)
    return worst


def analyze_aligned(als: list[Aligned], manifest: dict[str, Any], model: CompressorParams,
                    predicted: Optional[dict[str, np.ndarray]] = None) -> dict[str, Any]:
    """``predicted``: ``simulate_links`` output for the reference model (computed here if None)."""
    meas = measure_cells(als, manifest)
    cells = meas["cells"]
    base = {"version": VERSION, "kind": "complens_stereo_link", "sample_rate": als[0].sr,
            "markers": als[0].markers, "plan": manifest.get("plan"),
            "rested_gain_db": meas["rested_gain_db"]}
    if meas["missing"] or meas["wiring"]:
        reasons = []
        if meas["missing"]:
            reasons.append("no signal in the recording at the reference segment: "
                           + "; ".join(meas["missing"]))
        if meas["wiring"]:
            reasons.append("wiring: " + "; ".join(meas["wiring"]))
        return {**base, "valid": False, "link": None, "confidence": 0.0, "margin_db": None,
                "ambiguous": True, "errors": {}, "classification": {}, "cells": [],
                "correlation_effect_db": None, "warnings": [], "reasons": reasons}
    if predicted is None:
        audio = np.stack([als[0].probe, als[1].probe], axis=1)
        predicted = simulate_links(audio, manifest, model, als[0].sr)
    cls = {"all": classify(cells, predicted), "corr": classify(cells, predicted, "corr"),
           "uncorr": classify(cells, predicted, "uncorr")}
    warnings: list[str] = []
    ref_gr = [c["gr_db"][0 if c["main"] == "L" else 1] for c in cells if c["silent"]]
    ref_gr = [g for g in ref_gr if g is not None]
    if ref_gr and float(np.mean(ref_gr)) < MIN_REF_GR_DB:
        warnings.append(f"the reference cells reached only {float(np.mean(ref_gr)):.1f} dB of GR "
                        f"(wanted about {manifest['plan']['predicted_gr_db']:.0f}); the link cannot "
                        "be told reliably")
    allc = cls["all"]
    if allc["ambiguous"]:
        warnings.append(f"ambiguous: {allc['best']} beats {allc['second']} by only "
                        f"{allc['margin_db']:.2f} dB (need {allc['margin_threshold_db']:.2f}: "
                        f"max({MARGIN_FLOOR_DB:g}, {MARGIN_SE_FACTOR:g} x cell SE {allc['se_db']:.3f} dB))")
    pred_cells = [{"cell": c["cell"], "pred": {k: [float(v) for v in predicted[k][i]] for k in CANDIDATES}}
                  for i, c in enumerate(cells)]
    return {**base, "valid": True, "reasons": [],
            "link": allc["best"], "confidence": allc["confidence"], "margin_db": allc["margin_db"],
            "ambiguous": allc["ambiguous"], "errors": allc["errors"], "offsets": allc["offsets"],
            "classification": cls,
            "cells": [{**c, "pred": p["pred"]} for c, p in zip(cells, pred_cells)],
            "correlation_effect_db": correlation_effect(cells),
            "thresholds": {"margin_floor_db": MARGIN_FLOOR_DB, "margin_se_factor": MARGIN_SE_FACTOR,
                           "se_db": allc["se_db"], "margin_threshold_db": allc["margin_threshold_db"]}, "warnings": warnings}


def analyze_stereo_link(probe_path: str | Path, recorded_path: str | Path, model: CompressorParams,
                        manifest_path: Optional[str | Path] = None) -> dict[str, Any]:
    """``model``: the reference model (static curve and detector); its own stereo_link is ignored."""
    mp = Path(manifest_path) if manifest_path else Path(probe_path).with_name("probe.json")
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    if manifest.get("probe_type") != PROBE_TYPE:
        raise ValueError(f"{mp}: not a stereo link probe manifest")
    als = align_channels(probe_path, recorded_path, manifest)
    res = analyze_aligned(als, manifest, model)
    res["probe"], res["recorded"] = str(probe_path), str(recorded_path)
    return res


def save_stereo_link(res: dict[str, Any], out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "stereo_link.json"
    p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return p
