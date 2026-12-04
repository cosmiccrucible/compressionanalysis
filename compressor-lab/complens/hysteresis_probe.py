"""Hysteresis probe and its analysis (Revision 8).

Spec: docs/wizard-design.md, "Revision 8", Measurement. Question answered: does the unit's
gain-reduction (GR) versus level depend on the direction of the level change (a static loop),
or is any up / down difference only a slow release that has not settled?

Probe: a 1 kHz sine staircase, 2 dB steps, from ``start_below_db`` (10 dB) below the detector
threshold up to about ``top_gr_db`` (15 dB) of GR and back down (the top step once), run twice
without a pause but for ``rest_s`` seconds at the start level: once with a short dwell per step
(0.75 s) and once with a long one (3 s). About 2 min in total. Levels (sine RMS dBFS) come from the
reference model's static curve through ``LevelPlanner``, like the distortion probe. A static loop
(true hysteresis) has the same width at both dwells; a release that has not settled shrinks with
the dwell.

Analysis (``analyze_hysteresis``): per step, the settled GR at the end of the step (a coherent
lock-in over the last ``window_s`` seconds, an integer number of carrier periods), up and down per
level, the loop width per dwell (horizontal: the input-level distance between the up and the down
branch at equal GR, in dB, the quantity h of the play operator), and a verdict:

* ``none``         both widths below ``LOOP_MIN_DB``
* ``hysteresis``   the loop is there and does not shrink much with the dwell (long / short width
                   ratio >= ``SHRINK_RATIO``)
* ``memory-only``  the loop is there but shrinks with the dwell (ratio < ``SHRINK_RATIO``)

The verdict is a screen. ``fit_hysteresis(simulate, trace)`` is the authority: it simulates the full
model (with its own release behaviour) over h and keeps the h that explains the measured per-step GR,
so a slow release is not counted as hysteresis. Mixed cases (a real loop plus a slow release) are
decided there.

Per-step GR traces (the ``trace`` of ``fit_hysteresis`` and the value ``simulate`` returns) are 1-D
arrays with one value per ``hyst_step`` segment in manifest order, relative to the rested gain (the
mean of the first ``REST_STEPS`` steps, 10 .. 6 dB below the threshold). ``settled_from_gr`` makes one
from a sample-rate GR trace (a model render with ``record_gr``).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from .audio import write_wav
from .distortion_probe import SETTLE_GUARD_S, Aligned, align, coherent
from .dynamics_probe import LevelPlanner
from .model import CompressorParams

KIND = "complens_probe"
PROBE_TYPE = "hysteresis"
VERSION = 1

MAX_DURATION_S = 180.0
MIN_STEPS_UP = 4            # fewest steps in the up sweep when the budget forces a reduction
REST_STEPS = 3              # the first steps (far below the threshold) define the rested gain
GAIN_TOL_DB = 30.0          # presence gate: the rested gain must be within +-this of unity
SNR_MIN_DB = 10.0           # presence gate: the rested tone must be this far above the silences' floor
LOOP_MIN_DB = 0.4           # a loop narrower than this is no loop
SHRINK_RATIO = 0.6          # long / short loop width below this: the loop shrinks with the dwell
GR_BAND_LO_DB = 1.0         # loop width is measured for GR between this ...
GR_BAND_HI_FRAC = 0.9       # ... and this fraction of the top GR
# fit_hysteresis significance
FIT_H_MIN_DB = 0.3          # h below this is not significant
FIT_IMPROVE_FRAC = 0.25     # the error at h must be this much lower than at h = 0 ...
FIT_IMPROVE_ABS_DB = 0.05   # ... and at least this much lower (dB rms)


@dataclass
class HysteresisConfig:
    sample_rate: int = 48000
    freq_hz: float = 1000.0
    start_below_db: float = 10.0      # first level: detector peak this far below the threshold
    top_gr_db: float = 15.0           # last (top) step: closest level grid point to this GR
    step_db: float = 2.0
    dwell_short_s: float = 0.75
    dwell_long_s: float = 3.0
    ramp_s: float = 0.02
    rest_s: float = 2.0               # at the start level between the two staircases (not analysed)
    lead_in_s: float = 1.0
    tail_s: float = 1.0
    window_s: float = 0.25            # settled-GR window at the end of each step
    max_level_db: float = -4.0        # sine RMS; peak is then -1 dBFS
    budget_s: float = 150.0           # duration budget including the alignment markers


def _amp(level_db: float) -> float:
    return 10.0 ** (level_db / 20.0) * math.sqrt(2.0)


def _marker_extra_s(sr: int) -> float:
    from .markers import marker_layout
    return marker_layout(0, sr)["total_samples"] / sr


def planned_duration_s(cfg: HysteresisConfig, k_top: int) -> float:
    """Duration of the probe with alignment markers for k_top steps up (2 k_top + 1 per staircase)."""
    n = 2 * k_top + 1
    return (cfg.lead_in_s + n * cfg.dwell_short_s + cfg.rest_s + n * cfg.dwell_long_s + cfg.tail_s
            + _marker_extra_s(int(cfg.sample_rate)))


def plan_levels(params: CompressorParams, cfg: HysteresisConfig) -> dict[str, Any]:
    """Level grid (sine RMS dBFS) from below the threshold to about top_gr_db of GR, planned
    against the duration budget ``cfg.budget_s`` (with markers).

    The preferred grid is ``cfg.step_db`` (2 dB) up to ``cfg.top_gr_db``. A gentle ratio needs more
    steps than the budget allows; then the step is widened (3, then 4 dB), and only if that is not
    enough the top GR is reduced (never below ``MIN_STEPS_UP`` steps). Each change is a warning."""
    pl = LevelPlanner(params, cfg.sample_rate, cfg.freq_hz, channels=1)
    thr = pl.threshold_margin_db(0.0)        # sine RMS level at which the detector peak = threshold
    lo = thr - cfg.start_below_db
    gr_low = pl.gr_at(lo)
    top, _ = pl.level_for_depth(cfg.top_gr_db + gr_low)
    top = min(top, cfg.max_level_db)
    warnings: list[str] = []
    steps = [cfg.step_db] + [v for v in (3.0, 4.0) if v > cfg.step_db]
    span = max(top - lo, MIN_STEPS_UP * cfg.step_db)
    chosen = None
    for step in steps:
        k = max(MIN_STEPS_UP, int(round(span / step)))
        if planned_duration_s(cfg, k) <= cfg.budget_s:
            chosen = (step, k)
            break
    reduced = False
    if chosen is None:
        step = steps[-1]
        k = max(MIN_STEPS_UP, int(round(span / step)))
        while k > MIN_STEPS_UP and planned_duration_s(cfg, k) > cfg.budget_s:
            k -= 1
        chosen, reduced = (step, k), True
    step, k_top = chosen
    if step != cfg.step_db:
        warnings.append(f"step widened from {cfg.step_db:g} to {step:g} dB to fit the "
                        f"{cfg.budget_s:g} s budget")
    levels = [round(lo + k * step, 3) for k in range(k_top + 1)]
    while levels[-1] > cfg.max_level_db and len(levels) > MIN_STEPS_UP + 1:
        levels.pop()
    top_gr = pl.gr_at(levels[-1]) - gr_low
    if reduced:
        warnings.append(f"top GR reduced to {top_gr:.1f} dB (wanted {cfg.top_gr_db:g}) to fit the "
                        f"{cfg.budget_s:g} s budget")
    elif top_gr < cfg.top_gr_db - 3.0:
        warnings.append(f"top level {levels[-1]:.1f} dBFS gives only {top_gr:.1f} dB of GR "
                        f"(wanted about {cfg.top_gr_db:g})")
    return {"threshold_level_db": round(thr, 3), "gr_low_db": round(gr_low, 3), "levels_db": levels,
            "step_db": step, "top_gr_db": round(top_gr, 3),
            "predicted_gr_db": [round(pl.gr_at(v) - gr_low, 3) for v in levels],
            "duration_s": round(planned_duration_s(cfg, len(levels) - 1), 3), "warnings": warnings}


def staircase_order(n_levels: int) -> list[tuple[str, int]]:
    """(direction, level index): up 0..K, then down K-1..0."""
    k = n_levels - 1
    return [("up", i) for i in range(k + 1)] + [("down", i) for i in range(k - 1, -1, -1)]


def build_hysteresis_probe(params: CompressorParams, cfg: Optional[HysteresisConfig] = None,
                           markers: bool = False) -> tuple[np.ndarray, dict[str, Any]]:
    """(mono float array (n, 1), manifest). ``markers`` adds the alignment clicks."""
    cfg = cfg or HysteresisConfig()
    sr = int(cfg.sample_rate)
    plan = plan_levels(params, cfg)
    levels, pred = plan["levels_db"], plan["predicted_gr_db"]
    order = staircase_order(len(levels))
    ramp = max(2, int(round(cfg.ramp_s * sr)))
    w = 0.5 - 0.5 * np.cos(np.pi * np.arange(ramp) / ramp)
    parts: list[np.ndarray] = []
    segs: list[dict[str, Any]] = []
    pos = [0]
    phase = [0]                    # running sample index of the carrier (phase continuity)

    def add(x: np.ndarray, kind: str, level_db: Optional[float], **extra: Any) -> None:
        segs.append({"id": f"{kind}_{len(segs):03d}", "kind": kind, "start": round(pos[0] / sr, 9),
                     "duration": round(x.size / sr, 9), "level_db": level_db, **extra})
        parts.append(x)
        pos[0] += x.size

    def silence(sec: float, kind: str) -> None:
        add(np.zeros(int(round(sec * sr))), kind, None)

    def tone(amps: np.ndarray) -> np.ndarray:
        n = amps.size
        t = (phase[0] + np.arange(n)) / sr
        phase[0] += n
        return np.sin(2.0 * np.pi * cfg.freq_hz * t) * amps

    def stair(name: str, dwell: float, first_prev: float) -> float:
        n = int(round(dwell * sr))
        prev = first_prev
        for j, (direction, li) in enumerate(order):
            a = _amp(levels[li])
            env = np.full(n, a)
            env[:ramp] = prev + (a - prev) * w
            add(tone(env), "hyst_step", levels[li], staircase=name, direction=direction,
                level_index=li, step_index=j, dwell_s=dwell, freq_hz=cfg.freq_hz,
                rel_threshold_db=round(levels[li] - plan["threshold_level_db"], 3),
                predicted_gr_db=pred[li], waveform="sine")
            prev = a
        return prev

    silence(cfg.lead_in_s, "lead_in")
    prev = stair("short", cfg.dwell_short_s, 0.0)
    n_rest = int(round(cfg.rest_s * sr))
    a0 = _amp(levels[0])
    env = np.full(n_rest, a0)
    env[:ramp] = prev + (a0 - prev) * w
    add(tone(env), "rest", levels[0], freq_hz=cfg.freq_hz)
    stair("long", cfg.dwell_long_s, a0)
    # fade out the last step like the distortion probe does
    parts[-1] = parts[-1].copy()
    parts[-1][-ramp:] *= w[::-1]
    silence(cfg.tail_s, "tail")
    audio = np.concatenate(parts)[:, None]
    manifest: dict[str, Any] = {
        "version": 1, "kind": KIND, "probe_type": PROBE_TYPE, "sample_rate": sr, "channels": 1,
        "duration": round(audio.shape[0] / sr, 6), "lead_in_s": cfg.lead_in_s, "segments": segs,
        "plan": {"threshold_db": params.threshold_db, "ratio": params.ratio,
                 "threshold_level_db": plan["threshold_level_db"], "gr_low_db": plan["gr_low_db"],
                 "levels_db": levels, "predicted_gr_db": pred, "warnings": plan["warnings"],
                 "top_gr_db": plan["top_gr_db"], "step_db": plan["step_db"]},
        "config": {"freq_hz": cfg.freq_hz, "step_db": plan["step_db"], "dwells_s":
                   {"short": cfg.dwell_short_s, "long": cfg.dwell_long_s}, "ramp_s": cfg.ramp_s,
                   "rest_s": cfg.rest_s, "window_s": cfg.window_s,
                   "start_below_db": cfg.start_below_db, "top_gr_db": cfg.top_gr_db,
                   "rest_steps": REST_STEPS},
        "hysteresis": {"version": VERSION},
    }
    if markers:
        from .markers import add_markers
        audio, manifest = add_markers(audio, manifest, sr)
    manifest["peak_dbfs"] = round(20.0 * math.log10(max(float(np.max(np.abs(audio))), 1e-12)), 3)
    return audio, manifest


def write_hysteresis_probe(out_dir: str | Path, params: CompressorParams,
                           cfg: Optional[HysteresisConfig] = None, markers: bool = True,
                           bit_depth: int = 32) -> tuple[Path, Path, dict[str, Any]]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    audio, man = build_hysteresis_probe(params, cfg, markers=markers)
    if man["duration"] > MAX_DURATION_S:
        raise ValueError(f"hysteresis probe is {man['duration']:.1f} s, over {MAX_DURATION_S:g} s")
    wav, js = out / "probe.wav", out / "probe.json"
    write_wav(wav, audio, man["sample_rate"], bit_depth=bit_depth)
    js.write_text(json.dumps(man, indent=2), encoding="utf-8")
    return wav, js, man


# ---------------------------------------------------------------------------
# per-step settled values
# ---------------------------------------------------------------------------

def _steps(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    return [s for s in manifest["segments"] if s["kind"] == "hyst_step"]


def _window_edges(seg: dict[str, Any], sr: int, win_s: float, back: int = 0) -> tuple[int, int]:
    """Sample range of the settled window of a step (``back`` windows earlier than the last)."""
    end = int(round((seg["start"] + seg["duration"] - SETTLE_GUARD_S) * sr)) - back * int(round(win_s * sr))
    return end - int(round(win_s * sr)), end


def settled_from_gr(gr: np.ndarray, manifest: dict[str, Any], sample_rate: Optional[int] = None
                    ) -> np.ndarray:
    """Per-step settled GR (dB, relative to the rested GR) from a sample-rate GR trace in probe time."""
    sr = int(sample_rate or manifest["sample_rate"])
    g = np.asarray(gr, dtype=np.float64)
    if g.ndim == 2:
        g = g[:, 0]
    win_s = float(manifest["config"]["window_s"])
    steps = _steps(manifest)
    out = np.empty(len(steps))
    for i, s in enumerate(steps):
        a, b = _window_edges(s, sr, win_s)
        out[i] = float(np.mean(g[max(a, 0):min(b, g.size)]))
    return out - float(np.mean(out[:REST_STEPS]))


def _trace_array(trace: Any) -> np.ndarray:
    if isinstance(trace, dict):
        trace = trace["trace_gr_db"]
    return np.asarray(trace, dtype=np.float64)


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------

def _branch_level(gr: np.ndarray, levels: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Input level at which a (monotone-ised) GR branch reaches each GR in ``grid``."""
    g = np.maximum.accumulate(gr) + 1e-9 * np.arange(gr.size)
    return np.interp(grid, g, levels)


def loop_width(levels: np.ndarray, up: np.ndarray, down: np.ndarray) -> dict[str, Any]:
    """Loop of one staircase. ``up`` / ``down``: GR per level (down at the top = the up value).

    ``width_db``: median over GR in [GR_BAND_LO_DB, GR_BAND_HI_FRAC * top] of the input-level
    distance between the up and down branch at equal GR (h of a play operator). ``gap_db``: mean
    vertical difference down - up where the up branch is above GR_BAND_LO_DB; ``max_gap_db``:
    largest."""
    top = float(min(np.max(up), np.max(down)))
    hi = GR_BAND_HI_FRAC * top
    res: dict[str, Any] = {"width_db": None, "gap_db": None, "max_gap_db": None}
    gap = down - up
    sel = up > GR_BAND_LO_DB
    if np.any(sel):
        res["gap_db"] = float(np.mean(gap[sel]))
        res["max_gap_db"] = float(np.max(gap[sel]))
    if hi > GR_BAND_LO_DB + 1.0:
        grid = np.linspace(GR_BAND_LO_DB, hi, 40)
        res["width_db"] = float(np.median(_branch_level(up, levels, grid)
                                          - _branch_level(down, levels, grid)))
    return res


def hysteresis_verdict(width_short: Optional[float], width_long: Optional[float]
                       ) -> tuple[str, list[str]]:
    """(verdict, reasons): none / hysteresis / memory-only / inconclusive."""
    if width_short is None or width_long is None:
        return "inconclusive", ["a loop width could not be measured (too little gain reduction)"]
    big = max(width_short, width_long)
    if big < LOOP_MIN_DB:
        return "none", [f"both loop widths below {LOOP_MIN_DB:g} dB"]
    ratio = width_long / width_short if width_short > 1e-9 else 1.0
    if ratio >= SHRINK_RATIO:
        return "hysteresis", [f"loop {width_short:.2f} dB (short dwell) and {width_long:.2f} dB (long "
                              f"dwell): ratio {ratio:.2f} >= {SHRINK_RATIO:g}, it does not shrink "
                              "with the dwell"]
    return "memory-only", [f"loop {width_short:.2f} dB (short dwell) shrinks to {width_long:.2f} dB "
                           f"(long dwell): ratio {ratio:.2f} < {SHRINK_RATIO:g}, a slow release"]


def analyze_aligned(al: Aligned, manifest: dict[str, Any]) -> dict[str, Any]:
    """Analysis of an aligned recording (see ``analyze_hysteresis``)."""
    sr = al.sr
    cfg = manifest["config"]
    f = float(cfg["freq_hz"])
    win_s = float(cfg["window_s"])
    p = max(1, int(math.floor(win_s * f * al.scale)))
    n = int(round(p * sr / (f * al.scale)))
    steps = _steps(manifest)
    gain, drift, fund = [], [], []
    for s in steps:
        end = int(round((s["start"] + s["duration"] - SETTLE_GUARD_S) * sr))
        row = []
        for back in (0, 1):
            a, b = end - n * (1 + back), end - n * back
            if a < 0:
                row.append(float("nan"))
                continue
            r = coherent(al.window(a, b), p, 1)
            pr = coherent(al.probe[a:b], p, 1)
            row.append(r["fund_db"] - pr["fund_db"])
            if back == 0:
                fund.append(r["fund_db"])
        gain.append(row)
    gain_a = np.asarray(gain, dtype=np.float64)
    g_low = float(np.mean(gain_a[:REST_STEPS, 0]))
    if not math.isfinite(g_low) or abs(g_low) > GAIN_TOL_DB:
        # presence gate: the rested tone must come back within a tolerance of the played level
        # (a silent or disconnected take gives a gain of -100 dB or less and no verdict)
        why = (f"the recorded 1 kHz tone at the rested steps is {g_low:+.1f} dB relative to the probe "
               f"(allowed +-{GAIN_TOL_DB:g} dB): no signal in the recording")
        return {"version": VERSION, "kind": "complens_hysteresis", "sample_rate": sr, "valid": False,
                "verdict": "invalid", "reasons": [why], "width_short_db": None, "width_long_db": None,
                "width_ratio": None, "staircases": {}, "trace_gr_db": None,
                "rested_gain_db": g_low if math.isfinite(g_low) else None,
                "markers": al.markers, "clock_scale": al.scale, "plan": manifest.get("plan")}
    from .detector_probe import silence_floor_db
    floor = silence_floor_db(al, manifest)
    tone = float(np.mean(fund[:REST_STEPS]))
    if floor is not None and tone - floor < SNR_MIN_DB:
        why = (f"the recorded tone at the rested steps ({tone:.1f} dBFS) is only {tone - floor:.1f} dB above "
               f"the floor of the silences ({floor:.1f} dBFS; need {SNR_MIN_DB:g} dB): too noisy to measure")
        return {"version": VERSION, "kind": "complens_hysteresis", "sample_rate": sr, "valid": False,
                "verdict": "invalid", "reasons": [why], "width_short_db": None, "width_long_db": None,
                "width_ratio": None, "staircases": {}, "trace_gr_db": None,
                "rested_gain_db": g_low, "tone_db": tone, "floor_db": floor,
                "markers": al.markers, "clock_scale": al.scale, "plan": manifest.get("plan")}
    gr_last = g_low - gain_a[:, 0]
    gr_prev = g_low - gain_a[:, 1]
    levels = np.asarray(manifest["plan"]["levels_db"], dtype=np.float64)
    out_stairs: dict[str, Any] = {}
    for name in ("short", "long"):
        up = np.full(levels.size, np.nan)
        down = np.full(levels.size, np.nan)
        dr_up = np.zeros(levels.size)
        dr_dn = np.zeros(levels.size)
        for i, s in enumerate(steps):
            if s["staircase"] != name:
                continue
            tgt, dr = (up, dr_up) if s["direction"] == "up" else (down, dr_dn)
            tgt[s["level_index"]] = gr_last[i]
            dr[s["level_index"]] = gr_last[i] - gr_prev[i]
        down[-1] = up[-1]                      # the apex is shared
        lw = loop_width(levels, up, down)
        out_stairs[name] = {
            "dwell_s": float(manifest["config"]["dwells_s"][name]),
            "levels_db": [float(v) for v in levels],
            "up_gr_db": [float(v) for v in up], "down_gr_db": [float(v) for v in down],
            "drift_up_db": [float(v) for v in dr_up], "drift_down_db": [float(v) for v in dr_dn],
            "max_drift_db": float(max(np.nanmax(np.abs(dr_up)), np.nanmax(np.abs(dr_dn)))),
            **lw}
    ws, wl = out_stairs["short"]["width_db"], out_stairs["long"]["width_db"]
    verdict, reasons = hysteresis_verdict(ws, wl)
    return {
        "version": VERSION, "kind": "complens_hysteresis", "sample_rate": sr, "valid": True,
        "verdict": verdict, "reasons": reasons,
        "width_short_db": ws, "width_long_db": wl,
        "width_ratio": None if ws is None or wl is None or ws <= 1e-9 else float(wl / ws),
        "thresholds": {"loop_min_db": LOOP_MIN_DB, "shrink_ratio": SHRINK_RATIO},
        "staircases": out_stairs,
        "trace_gr_db": [float(v) for v in gr_last],
        "rested_gain_db": g_low, "markers": al.markers, "clock_scale": al.scale,
        "plan": manifest.get("plan"),
    }


def analyze_hysteresis(probe_path: str | Path, recorded_path: str | Path,
                       manifest_path: Optional[str | Path] = None) -> dict[str, Any]:
    mp = Path(manifest_path) if manifest_path else Path(probe_path).with_name("probe.json")
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    if manifest.get("probe_type") != PROBE_TYPE:
        raise ValueError(f"{mp}: not a hysteresis probe manifest")
    al = align(probe_path, recorded_path, manifest, first_kind="hyst_step")
    res = analyze_aligned(al, manifest)
    res["probe"], res["recorded"] = str(probe_path), str(recorded_path)
    return res


def save_hysteresis(res: dict[str, Any], out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "hysteresis.json"
    p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# fit
# ---------------------------------------------------------------------------

def fit_hysteresis(simulate: Callable[[float], Any], trace: Any,
                   h_grid: Optional[np.ndarray] = None, h_max: float = 6.0,
                   refine_iters: int = 8) -> dict[str, Any]:
    """Fit h (dB) of the play operator by simulating the full model.

    ``simulate(h_db)`` returns the per-step settled GR trace the model produces on the probe with
    that h (see the module note; ``settled_from_gr`` makes it from a sample-rate render);
    ``trace`` is the measured one (``analyze_hysteresis`` result or an array). The error is the rms
    difference over all steps (dB). A coarse grid (0.5 dB) is followed by a golden-section refinement
    around its minimum.

    Returns ``h_db``, ``error_db`` (at h), ``error_at_zero_db``, ``improvement`` (fraction),
    ``significant`` (h >= FIT_H_MIN_DB and the error at h is lower than at h = 0 by at least
    FIT_IMPROVE_FRAC and FIT_IMPROVE_ABS_DB) and ``error_curve`` (every evaluated h, ascending)."""
    if isinstance(trace, dict) and trace.get("valid") is False:
        raise ValueError("the hysteresis analysis is invalid: " + "; ".join(trace.get("reasons", [])))
    meas = _trace_array(trace)
    seen: dict[float, float] = {}

    def err(h: float) -> float:
        h = round(float(h), 6)
        if h not in seen:
            sim = np.asarray(simulate(h), dtype=np.float64).reshape(-1)
            if sim.size != meas.size:
                raise ValueError(f"simulate returned {sim.size} steps, the trace has {meas.size}")
            seen[h] = float(np.sqrt(np.mean((sim - meas) ** 2)))
        return seen[h]

    grid = np.arange(0.0, h_max + 1e-9, 0.5) if h_grid is None else np.asarray(h_grid, dtype=float)
    errs = [err(h) for h in grid]
    i = int(np.argmin(errs))
    if refine_iters > 0 and grid.size > 1:
        a = float(grid[max(i - 1, 0)])
        b = float(grid[min(i + 1, grid.size - 1)])
        gr = (math.sqrt(5.0) - 1.0) / 2.0
        c, d = b - gr * (b - a), a + gr * (b - a)
        for _ in range(refine_iters):
            if err(c) < err(d):
                b = d
            else:
                a = c
            c, d = b - gr * (b - a), a + gr * (b - a)
    best = min(seen, key=lambda h: seen[h])
    e0 = err(0.0)
    eb = seen[best]
    improvement = 0.0 if e0 <= 0.0 else float((e0 - eb) / e0)
    significant = bool(best >= FIT_H_MIN_DB and improvement >= FIT_IMPROVE_FRAC
                       and (e0 - eb) >= FIT_IMPROVE_ABS_DB)
    return {"h_db": float(best), "error_db": float(eb), "error_at_zero_db": float(e0),
            "error_at_zero": float(e0),
            "improvement": improvement, "significant": significant,
            "criteria": {"h_min_db": FIT_H_MIN_DB, "improve_frac": FIT_IMPROVE_FRAC,
                         "improve_abs_db": FIT_IMPROVE_ABS_DB},
            "error_curve": [{"h_db": h, "rms_db": seen[h]} for h in sorted(seen)],
            "n_steps": int(meas.size)}
