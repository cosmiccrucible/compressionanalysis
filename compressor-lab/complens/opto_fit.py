"""Fit the opto release model (parallel branches with exposure memory) to a dynamics capture.

Model (``release_mode = "opto"`` in :mod:`complens.model`): GR is the sum of K
parallel branches. Branch i follows ``w_i * u`` (u = static GR for the input
level) with a charging time constant when ``w_i * u`` is above its state and a
release time constant otherwise. Branch 0 charges with ``attack_ms``. The
"dose" variant additionally stretches branch 0's release by the fill of the
slowest branch.

Fitting works on one full-length trace of the dynamics probe: the 1 kHz lock-in
GR (relative to the rested pilot gain, as in ``analyze_dynamics``) and the
input level at 1 ms resolution. Every 1 kHz segment of the probe is a constant
level, so the control-rate simulation has a closed form per segment (exact for
the discrete recursion at 1 kHz); the optimiser therefore needs a few
milliseconds per evaluation. The generic loop (``fit_dynamics.simulate_dynamics``)
and the audio-rate ``UniversalCompressor`` are used to check it
(``tests/test_opto.py`` and :func:`control_rate_agreement`).

Objectives (both reported): ``rmse`` = GR RMSE (dB) over the trace, and
``logtime_t90`` (recommended) = the same error with each sample weighted by
1 / (time since the last level change + 50 ms), plus the mean squared
ln(t90 predicted / measured) over the matrix and gap cells (weight 1 dB^2).
Plain RMSE is dominated by the long near-zero tails and does not constrain
t90. Both exclude 5 ms around level transitions, the level reference and the
initial rest (the rested gain g0 is taken from the initial rest, so its own GR
is biased) and hold the random segment (plus its tail) out. The "BIC" used to
rank variants is a pseudo-BIC on the objective's mean square; under
``logtime_t90`` its t90 term dominates the ranking. Search: random multistart in log-parameter space followed by
Nelder-Mead refinement (numpy only).
"""

from __future__ import annotations

import copy
import json
import math
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from .audio import read_wav, smooth
from .dynamics import _slice_aligned, lockin_amp, lockin_window, recovery_times
from .fit import fit_multiexp
from .fit_dynamics import simulate_dynamics
from .model import (Biquad, BiquadSpec, CompressorParams, OPTO_DOSE_REF_DB, UniversalCompressor,
                    load_params, sine_detector_offset_db, target_gr)
from .release_shape import _nelder_mead

GRID_HZ = 1000.0
DT = 1.0 / GRID_HZ
SINE_CREST_DB = 20.0 * math.log10(math.sqrt(2.0))
EXCLUDE_S = 0.005                   # around level transitions
DECORRELATION_S = 0.05              # BIC effective sample spacing
SILENCE_DB = -120.0
TRACE_CODE = "tr-carrier-1"         # bump when the trace content changes (cache key / npz version token)
EXCLUDED_KINDS = ("reference_tone", "initial_rest")
SINE_KINDS = ("reference_tone", "initial_rest", "ref_burst", "ref_tail", "burst", "tail", "hard_burst",
              "pilot_gap", "probe_burst", "train_burst", "train_gap", "step_a", "step_b", "ladder_a", "ladder_b",
              "transient_bed", "random_seq")


# ---------------------------------------------------------------------------
# trace
# ---------------------------------------------------------------------------

@dataclass
class Trace:
    """Measured GR and input level of one dynamics capture on a 1 ms grid."""
    name: str
    t0_s: float                     # probe time of grid index 0
    gr: np.ndarray                  # measured GR (dB), NaN where undefined
    level_db: np.ndarray            # measured input level (peak domain, dB), SILENCE_DB in gaps
    seg_i0: np.ndarray              # segment start indices
    seg_n: np.ndarray               # segment lengths (grid steps)
    seg_level: np.ndarray           # segment input level (peak domain, dB)
    seg_kind: list[str]
    seg_cell: list[Optional[str]]
    seg_group: list[Optional[str]]
    seg_id: list[str]
    analysis: dict[str, Any]        # analyze-dynamics result (cells, g0, alignment)
    manifest: dict[str, Any]
    train_idx: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    holdout_idx: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    seg_of: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    since_s: np.ndarray = field(default_factory=lambda: np.zeros(0))   # time since the last level change
    gr_unit: float = 1.0            # 1 - auto_makeup when ``gr`` is in gain-cell units (see to_cell_units)
    carr: np.ndarray = field(default_factory=lambda: np.zeros(0))   # lock-in carrier (Hz) of every grid step

    @property
    def n(self) -> int:
        return int(self.gr.size)


def _carrier_grid(manifest: dict[str, Any], t0: float, n: int) -> np.ndarray:
    """Lock-in carrier (Hz) of every 1 ms grid step: the ``carrier_hz`` of the manifest segment (any kind,
    pilot rests included) that covers it, the manifest carrier where a segment has none."""
    carrier0 = float(manifest.get("carrier_hz", 1000.0))
    segs = sorted(manifest["segments"], key=lambda q: q["start"])
    carr = np.full(n, carrier0)
    for k, sg in enumerate(segs):
        a = int(round((float(sg["start"]) - t0) / DT))
        b = int(round(((segs[k + 1]["start"] if k + 1 < len(segs) else sg["start"] + sg["duration"]) - t0) / DT))
        a, b = max(a, 0), min(b, n)
        if b > a:
            carr[a:b] = float(sg.get("carrier_hz") or carrier0)
    return carr


def _segment_table(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Ordered constant-level segments from the first reference tone to the last tail."""
    segs = sorted(manifest["segments"], key=lambda s: s["start"])
    ref = next(s for s in segs if s["kind"] == "reference_tone")
    t0 = float(ref["start"])
    out: list[dict[str, Any]] = []
    last_end = t0
    for s in segs:
        if s["start"] < t0 - 1e-9:
            continue
        if s["kind"] == "gap":
            lvl = None
        elif s["kind"] in SINE_KINDS:
            lvl = s.get("level_db")
        else:
            continue
        if s["kind"] == "random_seq":
            for pc in s["pieces"]:
                out.append({"start": s["start"] + pc["offset_s"], "kind": "random_seq",
                            "cell": s.get("cell"), "group": s.get("group"), "id": s["id"],
                            "level": pc["level_db"]})
        else:
            out.append({"start": float(s["start"]), "kind": s["kind"], "cell": s.get("cell"),
                        "group": s.get("group"), "id": s["id"], "level": lvl})
        last_end = max(last_end, float(s["start"]) + float(s["duration"]))
    out.append({"start": last_end, "kind": "end"})
    return out


def _lockin_run(gr: np.ndarray, level: np.ndarray, probe: np.ndarray, proc: np.ndarray, sr: int,
                delay: int, carrier: float, w: int, g0: float, s_t0: int, step: int, ia: int, ib: int
                ) -> None:
    """Fill ``gr`` / ``level`` (grid indices ``ia:ib``) from the lock-in at ``carrier`` (window ``w`` samples,
    rested gain ``g0``), in 40 s chunks with a window margin on each side."""
    chunk = 40 * sr
    s0 = s_t0 + ia * step
    s_end = s_t0 + (ib - 1) * step + 1
    while s0 < s_end:
        s1 = min(s0 + chunk, s_end)
        a0 = max(0, s0 - w)
        a1 = min(probe.size, s1 + w)
        ai = lockin_amp(probe[a0:a1], a0, carrier, sr, w)
        ao = lockin_amp(_slice_aligned(proc, a0, a1, delay), a0, carrier, sr, w)
        first = max(ia, (s0 - s_t0 + step - 1) // step)
        idx = np.arange(first, ib)
        pos = s_t0 + idx * step
        sel = (pos >= s0) & (pos < s1)
        idx, pos = idx[sel], pos[sel] - a0
        aiv, aov = ai[pos], ao[pos]
        ok = aiv > 1e-7
        gdb = 20.0 * np.log10(np.maximum(aov, 1e-12) / np.maximum(aiv, 1e-12))
        gr[idx[ok]] = -(gdb[ok] - g0)
        level[idx[ok]] = 20.0 * np.log10(aiv[ok])
        s0 = s1


def build_trace(session_dir: str | Path, name: str, scratch: Optional[str | Path] = None,
                dynamics_analysis: Optional[str | Path] = None, *, probe_wav: Optional[str | Path] = None,
                recorded_wav: Optional[str | Path] = None, manifest_path: Optional[str | Path] = None) -> Trace:
    """Lock-in GR/level trace of ``<session_dir>/02_dynamics`` at 1 ms.

    Uses the alignment delay and rested gain g0 stored in the ``analyze-dynamics``
    result (``02_dynamics/analysis/dynamics.json``), so GR is exactly what that
    analysis reports, only continuous over the whole file. Each segment is read at its own
    ``carrier_hz`` (manifest metadata; default the manifest carrier) with that carrier's lock-in
    window and rested gain ``analysis["g0"][carrier]``, as ``analyze_dynamics`` does per cell; a
    carrier without a g0 entry leaves its GR NaN (``analyze_dynamics`` falls back to the 1 kHz g0 there; the
    trace drops those samples instead). The level is the peak-domain amplitude at every carrier.
    """
    ddir = Path(session_dir) / "02_dynamics"
    manifest = json.loads((Path(manifest_path) if manifest_path else ddir / "dynamics.json").read_text(encoding="utf-8"))
    if dynamics_analysis:
        apath = Path(dynamics_analysis)
    else:   # a rest-corrected analysis (write_rest_analysis) takes precedence when present
        apath = ddir / "analysis" / REST_ANALYSIS_NAME
        if not apath.exists():
            apath = ddir / "analysis" / "dynamics.json"
    analysis = json.loads(apath.read_text(encoding="utf-8"))
    carrier0 = float(manifest.get("carrier_hz", 1000.0))
    g0_key = float(analysis["g0"][str(int(carrier0))]["g0_db"])
    sr = int(manifest["sample_rate"])
    step = sr * DT
    if abs(step - round(step)) > 1e-9:
        raise ValueError("sample rate must be a multiple of 1 kHz for the 1 ms grid")
    step = int(round(step))
    table = _segment_table(manifest)
    t0 = float(table[0]["start"])
    s_t0 = int(round(t0 * sr))
    n = int(round((table[-1]["start"] - t0) / DT))
    # every segment is read at its own carrier with that carrier's lock-in window and rested gain g0
    # (the carrier cells of the dynamics probe sit at 100 Hz / 5 kHz; the pilot rests and tails around them too)
    g0_tab = {k: float(v["g0_db"]) for k, v in analysis["g0"].items()}
    g0_tab[str(int(carrier0))] = g0_key
    g0_sig = ",".join(f"{k}:{g0_tab[k]:.9f}" for k in sorted(g0_tab, key=int))
    carr = _carrier_grid(manifest, t0, n)
    cache = None
    if scratch is not None:
        Path(scratch).mkdir(parents=True, exist_ok=True)
        cache = Path(scratch) / f"trace_{name}.npz"
    if cache is not None and cache.exists():
        z = np.load(cache)
        gr, level = z["gr"], z["level"]
        if (gr.size != n or "code" not in z.files or str(z["code"]) != TRACE_CODE
                or "g0sig" not in z.files or str(z["g0sig"]) != g0_sig):
            gr = level = None   # stale: other length / older trace code (single-carrier lock-in) / other rested gains
    else:
        gr = level = None
    if gr is None:
        probe_all, _ = read_wav(probe_wav or ddir / "probe.wav")
        proc_all, sr2 = read_wav(recorded_wav or ddir / "recorded.wav")
        if sr2 != sr:
            raise ValueError("sample rate mismatch between probe and recording")
        probe = np.ascontiguousarray(probe_all[:, 0])
        proc = np.ascontiguousarray(proc_all[:, 0])
        del probe_all, proc_all
        delay = int(analysis["alignment"]["delay_used_samples"])
        gr = np.full(n, np.nan)
        level = np.full(n, SILENCE_DB)
        for c in sorted(set(carr.tolist())):
            w = lockin_window(c, sr)
            g0 = g0_tab.get(str(int(c)), float("nan"))      # no rested gain at this carrier: GR stays NaN
            on = np.concatenate(([0], (carr == c).view(np.int8), [0]))
            edges = np.flatnonzero(np.diff(on))
            for ia, ib in zip(edges[0::2], edges[1::2]):    # contiguous runs of this carrier
                _lockin_run(gr, level, probe, proc, sr, delay, c, w, g0, s_t0, step, int(ia), int(ib))
        del probe, proc
        if cache is not None:
            np.savez_compressed(cache, gr=gr, level=level, g0=g0_key, code=TRACE_CODE, g0sig=g0_sig)

    i0 = np.array([int(round((t["start"] - t0) / DT)) for t in table], dtype=np.int64)
    seg_n = np.diff(i0)
    keep = seg_n > 0
    seg_i0 = i0[:-1][keep]
    seg_n = seg_n[keep]
    rows = [t for t, k in zip(table[:-1], keep) if k]
    seg_level = np.array([SILENCE_DB if r["level"] is None else r["level"] + SINE_CREST_DB
                          for r in rows], dtype=np.float64)
    tr = Trace(name=name, t0_s=t0, gr=gr, level_db=level, seg_i0=seg_i0, seg_n=seg_n.astype(np.int64),
               seg_level=seg_level, seg_kind=[r["kind"] for r in rows],
               seg_cell=[r.get("cell") for r in rows], seg_group=[r.get("group") for r in rows],
               seg_id=[r["id"] for r in rows], analysis=analysis, manifest=manifest,
               carr=carr)
    _finish_masks(tr)
    return tr


REST_ANALYSIS_NAME = "dynamics_rest.json"
REST_TAIL_S = 3.0


def estimate_rest_offset_db(tr: Trace) -> dict[str, Any]:
    """GR (dB, negative when the unit is above the g0 gain) the trace shows at rest.

    Median over the last ``REST_TAIL_S`` of every 15 s tail that follows a short burst
    (reference tails after 50 ms bursts and tails of 0.2 s matrix bursts), where the unit has
    had the longest time to recover. A value far from 0 means g0 (taken from the initial
    rest after the level reference) was measured while the unit was still compressed.
    """
    vals = []
    n_tail = int(round(REST_TAIL_S / DT))
    for k, kind in enumerate(tr.seg_kind):
        if kind not in ("ref_tail", "tail") or int(tr.seg_n[k]) < 4 * n_tail:
            continue
        if kind == "tail" and k > 0 and int(tr.seg_n[k - 1]) * DT > 0.25:
            continue            # long bursts leave a slower, still decaying tail
        if tr.seg_group[k] not in ("matrix", "carrier", None):
            continue
        a, m = int(tr.seg_i0[k]), int(tr.seg_n[k])
        if tr.carr.size == tr.n and abs(tr.carr[a + m - 1] - float(tr.manifest.get("carrier_hz", 1000.0))) > 1.0:
            continue            # other carriers are read against their own g0 (write_rest_analysis corrects the main one)
        g = tr.gr[a + m - n_tail:a + m]
        g = g[np.isfinite(g)]
        if g.size:
            vals.append(float(np.median(g)))
    if not vals:
        raise ValueError("no short-burst tails to estimate the rested gain from")
    return {"offset_db": float(np.median(vals)), "n_tails": len(vals), "values_db": vals}


def write_rest_analysis(session_dir: str | Path, scratch: Optional[str | Path] = None,
                        offset_db: Optional[float] = None, log: Callable[[str], None] = print
                        ) -> dict[str, Any]:
    """Re-run analyze-dynamics with the rested gain taken from the recovered tails.

    The tool takes g0 from the end of the initial rest, which follows the 1 kHz level
    reference; a slow auto release (SSL) leaves the unit compressed there. The corrected
    g0 is ``g0 - offset`` (offset = GR the long tails show, ``estimate_rest_offset_db``).
    Writes ``02_dynamics/analysis/dynamics_rest.json`` (same content as dynamics.json plus
    a ``rest_correction`` entry) which ``build_trace`` then prefers.
    """
    from . import dynamics as dyn
    sdir = Path(session_dir)
    ddir = sdir / "02_dynamics"
    base = ddir / "analysis" / "dynamics.json"
    old = json.loads(base.read_text(encoding="utf-8"))
    carrier = float(json.loads((ddir / "dynamics.json").read_text(encoding="utf-8")).get("carrier_hz", 1000.0))
    g0_old = float(old["g0"][str(int(carrier))]["g0_db"])
    info: dict[str, Any] = {}
    if offset_db is None:
        tr = build_trace(sdir, sdir.name + "_orig", scratch, dynamics_analysis=base)
        info = estimate_rest_offset_db(tr)
        offset_db = info["offset_db"]
    g0_new = g0_old - float(offset_db)
    log(f"rested gain: g0 {g0_old:.4f} -> {g0_new:.4f} dB (tails show GR {offset_db:.3f} dB)")
    orig_g0 = dyn._g0

    def patched(ctx, seg, c, mode="tail", skip_s=2.0):
        g, inf = orig_g0(ctx, seg, c, mode, skip_s)
        return (g0_new, inf) if abs(c - carrier) < 1.0 else (g, inf)

    dyn._g0 = patched
    try:
        res = dyn.analyze_dynamics(ddir / "probe.wav", ddir / "recorded.wav", ddir / "dynamics.json",
                                   g0_mode=old.get("g0_mode", "tail"), channel=int(old.get("channel", 0)))
    finally:
        dyn._g0 = orig_g0
    res["rest_correction"] = {"g0_original_db": g0_old, "g0_db": g0_new, "offset_db": float(offset_db),
                              "method": "median of the last 3 s of tails after bursts <= 0.2 s",
                              **{k: v for k, v in info.items() if k != "offset_db"}}
    (ddir / "analysis" / REST_ANALYSIS_NAME).write_text(json.dumps(res, indent=1), encoding="utf-8")
    rep = dyn.write_report(res)
    note = (f"> Rest-corrected analysis: g0 {g0_old:.3f} -> {g0_new:.3f} dB (the unit shows GR "
            f"{offset_db:.3f} dB at the end of 15 s tails after short bursts; see `write_rest_analysis`).\n\n")
    (ddir / "analysis" / "dynamics_rest_report.md").write_text(note + rep, encoding="utf-8")
    return res["rest_correction"]


def _finish_masks(tr: Trace) -> None:
    n = tr.n
    seg_of = np.zeros(n, dtype=np.int32)
    for k, (a, m) in enumerate(zip(tr.seg_i0, tr.seg_n)):
        seg_of[a:a + m] = k
    tr.seg_of = seg_of
    valid = np.isfinite(tr.gr)
    near = np.zeros(n, dtype=bool)
    ex = int(round(EXCLUDE_S / DT))
    last = np.zeros(n, dtype=np.int64)
    sr = int(tr.manifest.get("sample_rate", 48000))
    carr = tr.carr if tr.carr.size == n else None

    def half_window(i: int) -> int:     # the lock-in window smears a transition by half its length (grid steps)
        if carr is None:
            return ex
        w = max(lockin_window(float(carr[max(i - 1, 0)]), sr), lockin_window(float(carr[min(i, n - 1)]), sr))
        return max(ex, int(math.ceil(w / 2.0 / sr / DT)))

    for k in range(len(tr.seg_i0)):
        prev = tr.seg_level[k - 1] if k > 0 else SILENCE_DB
        if abs(tr.seg_level[k] - prev) > 0.05:
            a = int(tr.seg_i0[k])
            e = half_window(a)
            near[max(0, a - e):a + e] = True
            last[a] = a
    if carr is not None:                # a carrier change (pilot rest at another carrier) smears the same way
        for a in (np.flatnonzero(np.abs(np.diff(carr)) > 1.0) + 1).tolist():
            e = half_window(a)
            near[max(0, a - e):a + e] = True
    tr.since_s = (np.arange(n) - np.maximum.accumulate(last)) * DT
    valid &= ~near
    kinds = np.array(tr.seg_kind)[seg_of]
    groups = np.array([g or "" for g in tr.seg_group])[seg_of]
    excluded = np.isin(kinds, EXCLUDED_KINDS) | (kinds == "gap")
    hold = valid & (groups == "random") & ~excluded
    train = valid & ~excluded & (groups != "random")
    tr.train_idx = np.flatnonzero(train)
    tr.holdout_idx = np.flatnonzero(hold)


# ---------------------------------------------------------------------------
# closed-form control-rate evaluators (exact for the 1 kHz recursion)
# ---------------------------------------------------------------------------

def is_feedback(p: CompressorParams) -> bool:
    """The feedback test of ``model.UniversalCompressor`` (topology or sidechain source)."""
    return p.topology == "feedback" or p.sidechain_source == "output"


def cell_gr_unit(p: CompressorParams) -> float:
    """``1 - auto_makeup``: measured gain change (lock-in GR) = gain-cell GR x this factor. 1.0 for
    ``|1 - auto| < 0.2`` (auto about 1 is unidentifiable: the output level no longer carries the GR)."""
    d = 1.0 - float(p.auto_makeup)
    return d if abs(d) >= 0.2 else 1.0


def to_cell_units(tr, p: CompressorParams):
    """Copy of ``tr`` (Trace or MainTrace) whose ``gr`` is in gain-cell units, the units of the static
    curve, of ``model.process(record_gr=True)`` and of every fit target (``gr / (1 - auto_makeup)``).
    ``tr.gr_unit`` keeps the factor so a score can be reported in measured gain-change units. The trace
    is returned unchanged when the factor is 1 (auto_makeup 0: bit-identical to the unconverted
    trace) or when it is already converted."""
    unit = cell_gr_unit(p)
    if unit == 1.0 or getattr(tr, "gr_unit", 1.0) != 1.0:
        return tr
    out = copy.copy(tr)
    out.gr = np.asarray(tr.gr, dtype=np.float64) / unit
    out.gr_unit = unit
    return out


TEACHER_TAIL_STEPS = 600            # window of a steady segment: its last 0.6 s ...
TEACHER_SKIP_STEPS = 100            # ... without the first 0.1 s (shorter: the first fifth), as segment_target


def teacher_forced_targets(tr: "Trace", p: CompressorParams, det_offset_db: float,
                           lut: Optional[tuple[np.ndarray, np.ndarray]] = None) -> np.ndarray:
    """Static target (dB) per segment of a dynamics trace for a FEEDBACK static curve.

    A feedback detector reads the gain-cell output: the input level minus the GR the unit applied.
    The applied GR is the measured one (``tr.gr`` is the gain change against the rested gain, so the
    gain-cell GR is ``gr / (1 - auto_makeup)``, the conversion of analysis.py's ``det = o - g0 -
    auto * gr``; ``to_cell_units`` does it, here and for the fit data). Per segment the target is the mean of the static curve over the segment window
    (last 0.6 s without the first 0.1 s) at ``level + offset - GR``; gaps are 0."""
    lv, tv = lut if lut is not None else _target_lut(p)
    tr = to_cell_units(tr, p)
    u = np.zeros(len(tr.seg_i0), dtype=np.float64)
    for k, (a, m) in enumerate(zip(tr.seg_i0, tr.seg_n)):
        level = float(tr.seg_level[k])
        if level <= SILENCE_DB + 1e-9:
            continue
        a, m = int(a), int(m)
        lo = max(0, m - TEACHER_TAIL_STEPS)
        lo += min(TEACHER_SKIP_STEPS, (m - lo) // 5)
        g = tr.gr[a + lo:a + m]
        g = g[np.isfinite(g)]
        if g.size == 0:
            u[k] = float(np.interp(level + det_offset_db, lv, tv))
        else:
            u[k] = float(np.mean(np.interp(level + det_offset_db - g, lv, tv)))
    return u


class Sim:
    """Segment structure plus per-segment static target for one (trace, static curve).

    ``tol`` (dB) is the convergence threshold of the level-dependent attack scan: once the
    overshoot of branch 0 is below it the rest of the segment uses the closed form (exact
    to ~tol). The default is far below the 1e-9 dB agreement the tests demand; the search
    uses a looser value (``SEARCH_TOL_DB``).
    """

    def __init__(self, tr: Optional[Trace], static: Optional[CompressorParams], det_offset_db: float,
                 tol: float = 1e-12, *, i0: Optional[np.ndarray] = None, cnt: Optional[np.ndarray] = None,
                 u: Optional[np.ndarray] = None, n: Optional[int] = None):
        if tr is not None:
            self.n = tr.n
            self.i0 = tr.seg_i0
            self.cnt = tr.seg_n
            if is_feedback(static):
                # Revision 10: the detector of a feedback unit reads the gain-cell output, so the
                # per-segment target is taken from the measured GR (teacher forcing); the series stays
                # precomputed and the engines (numpy, torch) are unchanged.
                self.u = teacher_forced_targets(tr, static, det_offset_db)
            else:
                cache: dict[float, float] = {}
                uu = []
                for lv in tr.seg_level:
                    key = float(lv)
                    if key not in cache:
                        cache[key] = 0.0 if key <= SILENCE_DB + 1e-9 else target_gr(key + det_offset_db, static)
                    uu.append(cache[key])
                self.u = np.array(uu, dtype=np.float64)
        else:
            self.i0, self.cnt = np.asarray(i0), np.asarray(cnt)
            self.u = np.asarray(u, dtype=np.float64)
            self.n = int(n if n is not None else int(self.i0[-1] + self.cnt[-1]))
        self.tol = float(tol)
        mx = int(self.cnt.max()) + 2
        self.m = np.arange(mx, dtype=np.float64)      # step counters


SEARCH_TOL_DB = 1e-6


def _tau_steps(ms: float) -> float:
    return max(float(ms) * 0.001 * GRID_HZ, 1.0)


def _charge0(y0: float, t: float, ta: float, c_lvl: float, fh: Optional[np.ndarray], n: int,
             m1: np.ndarray, tol: float) -> np.ndarray:
    """Branch 0 charging towards ``t`` for ``n`` steps with the refined attack.

    Per step the charge fraction is 1 - exp(-f / ta), f = fh[j] * (1 + c_lvl * (t - y)) with
    fh the history factor (>= 1, state before step j) and c_lvl = k_lvl / OPTO_DOSE_REF_DB.
    Without the level term the recursion is linear and has the closed form
    t + (y0 - t) exp(-cumsum(fh) / ta); with it the overshoot t - y is stepped exactly until
    it drops below ``tol`` and the (then plain) remainder uses the closed form.
    """
    if c_lvl <= 0.0:
        if fh is not None:
            return t + (y0 - t) * np.exp(-np.cumsum(fh) / ta)
        return t + (y0 - t) * np.exp(-m1[:n] / ta)
    over = t - y0
    jmax = min(n, int(ta * math.log(max(over, 1.0) / tol)) + 2)
    fl = fh[:jmax].tolist() if fh is not None else None
    expm1 = math.expm1
    y = y0
    buf: list[float] = []
    app = buf.append
    j = 0
    if fl is None:
        while j < jmax:
            over = t - y
            if over <= tol:
                break
            y += over * -expm1(-(1.0 + c_lvl * over) / ta)
            app(y)
            j += 1
    else:
        while j < jmax:
            over = t - y
            if over <= tol:
                break
            y += over * -expm1(-(fl[j] * (1.0 + c_lvl * over)) / ta)
            app(y)
            j += 1
    out = np.empty(n)
    out[:j] = buf
    if j < n:
        if fh is None:
            out[j:] = t + (y - t) * np.exp(-m1[:n - j] / ta)
        else:
            out[j:] = t + (y - t) * np.exp(-np.cumsum(fh[j:]) / ta)
    return out


def _release_seg(t: float, y0: float, m1: np.ndarray, inv: float, kk: float) -> np.ndarray:
    """Exponential release towards ``t`` from ``y0``; ``kk`` > 0 adds the linear-in-dB term of
    the combined law (exact for ``opto_step``: y <- t + (y - t) c - lin, clamped at ``t``)."""
    if kk > 0.0:
        return t + np.maximum((y0 - t + kk) * np.exp(-m1 * inv) - kk, 0.0)
    return t + (y0 - t) * np.exp(-m1 * inv)


def _lin_kk(lin_db_s: float, tau_steps: float) -> float:
    """Closed-form constant of the linear release term for a branch with ``tau_steps``."""
    return lin_db_s * DT / (-math.expm1(-1.0 / tau_steps)) if lin_db_s > 0.0 else 0.0


def predict_opto_ext(sim: Sim, w: list[float], tc: list[float], tr: list[float], k_dose: float = 0.0,
                     k_lvl: float = 0.0, k_hist: float = 0.0, hist_mid: bool = False,
                     creep: float = 0.0, combine_max: bool = False, lin_db_s: float = 0.0) -> np.ndarray:
    """K-branch opto GR with the optional attack refinements (level, history, creep).

    Exact for the discrete recursion of ``model.opto_step`` at 1 kHz (see ``_charge0``).
    """
    kk = len(w)
    last = kk - 1
    out = np.empty(sim.n, dtype=np.float64)
    y = np.zeros(kk)
    inv_c = [1.0 / _tau_steps(t) for t in tc]
    inv_r = [1.0 / _tau_steps(t) for t in tr]
    ta = _tau_steps(tc[0])
    tr0 = _tau_steps(tr[0])
    wref = max(w[last] * OPTO_DOSE_REF_DB, 1e-6)
    c_lvl = k_lvl / OPTO_DOSE_REF_DB
    need_m = k_dose > 0.0 or k_hist > 0.0
    kk_lin = _lin_kk(lin_db_s, _tau_steps(tr[last]))
    for s in range(len(sim.i0)):
        n = int(sim.cnt[s])
        u = float(sim.u[s])
        m1 = sim.m[1:n + 1]
        total = np.zeros(n)
        yk0 = y[last]
        tk = w[last] * u * (1.0 + creep)
        yk_before = None
        if need_m:
            if tk > yk0:
                yk_before = tk + (yk0 - tk) * np.exp(-sim.m[:n] * inv_c[last])
            else:
                yk_before = _release_seg(tk, yk0, sim.m[:n], inv_r[last], kk_lin)
        fh = (1.0 + k_hist * yk_before / wref) if k_hist > 0.0 else None
        for i in range(kk):
            t = tk if i == last else w[i] * u
            y0 = y[i]
            if t > y0:
                if i == 0 and (c_lvl > 0.0 or fh is not None):
                    yi = _charge0(y0, t, ta, c_lvl, fh, n, m1, sim.tol)
                elif hist_mid and fh is not None and 0 < i < last:
                    yi = t + (y0 - t) * np.exp(-np.cumsum(fh) * inv_c[i])
                else:
                    yi = t + (y0 - t) * np.exp(-m1 * inv_c[i])
            elif i == 0 and k_dose > 0.0:
                eff = tr0 * (1.0 + k_dose * yk_before / wref)
                yi = t + (y0 - t) * np.exp(-np.cumsum(1.0 / eff))
            else:
                yi = _release_seg(t, y0, m1, inv_r[i], kk_lin if i == last else 0.0)
            y[i] = yi[-1]
            if combine_max:
                np.maximum(total, yi, out=total)
            else:
                total += yi
        out[sim.i0[s]:sim.i0[s] + n] = total
    return out


def predict_opto(sim: Sim, w: list[float], tc: list[float], tr: list[float],
                 k_dose: float = 0.0, k_lvl: float = 0.0, k_hist: float = 0.0,
                 hist_mid: bool = False, creep: float = 0.0, combine_max: bool = False,
                 lin_db_s: float = 0.0) -> np.ndarray:
    """K-branch opto GR for every grid step (tc[0] is the attack time constant, ms).

    ``combine_max``: GR is the largest branch state instead of their sum."""
    if k_lvl > 0.0 or k_hist > 0.0 or hist_mid or creep > 0.0 or lin_db_s > 0.0:
        return predict_opto_ext(sim, w, tc, tr, k_dose, k_lvl, k_hist, hist_mid, creep, combine_max,
                                lin_db_s)
    kk = len(w)
    out = np.empty(sim.n, dtype=np.float64)
    y = np.zeros(kk)
    inv_c = [1.0 / _tau_steps(t) for t in tc]
    inv_r = [1.0 / _tau_steps(t) for t in tr]
    tr0 = _tau_steps(tr[0])
    wref = max(w[kk - 1] * OPTO_DOSE_REF_DB, 1e-6)
    last, kk_lin = kk - 1, 0.0        # lin_db_s > 0 goes through predict_opto_ext
    for s in range(len(sim.i0)):
        n = int(sim.cnt[s])
        u = float(sim.u[s])
        m1 = sim.m[1:n + 1]
        total = np.zeros(n)
        yk0 = y[kk - 1]
        yk_before = None
        if k_dose > 0.0:
            tk = w[kk - 1] * u
            inv = inv_c[kk - 1] if tk > yk0 else inv_r[kk - 1]
            yk_before = tk + (yk0 - tk) * np.exp(-sim.m[:n] * inv)
        for i in range(kk):
            t = w[i] * u
            y0 = y[i]
            if t > y0:
                yi = t + (y0 - t) * np.exp(-m1 * inv_c[i])
            elif i == 0 and yk_before is not None:
                eff = tr0 * (1.0 + k_dose * yk_before / wref)
                yi = t + (y0 - t) * np.exp(-np.cumsum(1.0 / eff))
            else:
                yi = _release_seg(t, y0, m1, inv_r[i], kk_lin if i == last else 0.0)
            y[i] = yi[-1]
            if combine_max:
                np.maximum(total, yi, out=total)
            else:
                total += yi
        out[sim.i0[s]:sim.i0[s] + n] = total
    return out


def predict_combined(sim: Sim, tau_a: float, tau_r: float, r_lin_db_s: float) -> np.ndarray:
    """Single follower: attack tau_a, release tau_r plus linear-in-dB rate (release_shape law)."""
    out = np.empty(sim.n, dtype=np.float64)
    y = 0.0
    inv_a = 1.0 / _tau_steps(tau_a)
    tr = _tau_steps(tau_r)
    c = math.exp(-1.0 / tr)
    kk = r_lin_db_s * DT / (-math.expm1(-1.0 / tr))
    for s in range(len(sim.i0)):
        n = int(sim.cnt[s])
        u = float(sim.u[s])
        m1 = sim.m[1:n + 1]
        if u > y:
            seg = u + (y - u) * np.exp(-m1 * inv_a)
        else:
            seg = u + np.maximum((y - u + kk) * np.exp(-m1 / tr) - kk, 0.0)
        y = float(seg[-1])
        out[sim.i0[s]:sim.i0[s] + n] = seg
    return out


def predict_dual(sim: Sim, tau_a: float, tau_f: float, tau_s: float, frac: float) -> np.ndarray:
    """Existing dual release (fast/slow states, direction decided by the summed GR, no hold)."""
    out = np.empty(sim.n, dtype=np.float64)
    gf = gs = 0.0
    inv_a = 1.0 / _tau_steps(tau_a)
    inv_f = 1.0 / _tau_steps(tau_f)
    inv_s = 1.0 / _tau_steps(tau_s)
    for s in range(len(sim.i0)):
        n = int(sim.cnt[s])
        u = float(sim.u[s])
        uf, us = u * frac, u * (1.0 - frac)
        m1 = sim.m[1:n + 1]
        gr0 = gf + gs
        if u > gr0:
            ea = np.exp(-m1 * inv_a)
            f_arr = uf + (gf - uf) * ea
            s_arr = us + (gs - us) * ea
        else:
            f_arr = uf + (gf - uf) * np.exp(-m1 * inv_f)
            s_arr = us + (gs - us) * np.exp(-m1 * inv_s)
            tot = f_arr + s_arr
            prev = np.concatenate(([gr0], tot[:-1]))
            cross = np.flatnonzero(prev < u)
            if cross.size:
                j = int(cross[0])            # steps j.. charge from the state after j updates
                fj, sj = f_arr[j - 1], s_arr[j - 1]
                m2 = sim.m[1:n - j + 1]
                ea = np.exp(-m2 * inv_a)
                f_arr[j:] = uf + (fj - uf) * ea
                s_arr[j:] = us + (sj - us) * ea
        gf, gs = float(f_arr[-1]), float(s_arr[-1])
        out[sim.i0[s]:sim.i0[s] + n] = f_arr + s_arr
    return out


# ---------------------------------------------------------------------------
# variants
# ---------------------------------------------------------------------------

@dataclass
class Variant:
    name: str
    kind: str                       # opto | single | combined | dual
    k: int = 1                      # opto branches
    dose: bool = False
    lvl: bool = False               # level-dependent attack of branch 0 (k_lvl)
    hist: bool = False              # history-dependent attack (k_hist)
    creep: bool = False             # plateau creep of the slowest branch (c_creep)
    mid: bool = False               # history factor also on the middle branches' charge
    maxc: bool = False              # GR = max of the branch states (opto_combine "max"), K = 2 only
    lin: bool = False               # extra linear-in-dB release of the slowest branch (r_lin_db_s)
    names: list[str] = field(default_factory=list)
    lo: list[float] = field(default_factory=list)
    hi: list[float] = field(default_factory=list)

    @property
    def n_params(self) -> int:
        return len(self.names)


def make_variant(kind: str, k: int = 2, dose: bool = False, lvl: bool = False, hist: bool = False,
                 creep: bool = False, mid: bool = False, lin: bool = False) -> Variant:
    """Parameter names and (natural-unit) bounds; the optimiser works on their logs.

    ``kind`` "opto_max" is the K = 2 opto variant with the max combiner (free branch weights
    w1, w2 <= 1 instead of 1 - w2, w2)."""
    spec: list[tuple[str, float, float]]
    maxc = kind == "opto_max"
    if maxc:
        if k != 2 or lvl or hist or creep or mid:
            raise ValueError("opto_max supports K = 2 with at most the dose term")
        kind = "opto"
    if kind == "opto":
        if maxc:
            spec = [("attack_ms", 1.0, 200.0), ("tau_r1_ms", 5.0, 150.0), ("w1", 0.05, 1.0),
                    ("tau_c2_ms", 1.0, 30000.0), ("tau_r2_ms", 100.0, 30000.0), ("w2", 0.05, 1.0)]
        elif k == 2:
            spec = [("attack_ms", 1.0, 200.0), ("tau_r1_ms", 5.0, 150.0), ("w2", 0.02, 0.95),
                    ("tau_c2_ms", 1.0, 30000.0), ("tau_r2_ms", 100.0, 30000.0)]
        elif k == 3:
            spec = [("attack_ms", 1.0, 200.0), ("tau_r1_ms", 5.0, 150.0), ("f2", 0.02, 0.9),
                    ("tau_c2_ms", 1.0, 5000.0), ("tau_r2_ms", 100.0, 3000.0), ("f3", 0.02, 0.9),
                    ("tau_c3_ms", 1.0, 60000.0), ("tau_r3_ms", 500.0, 30000.0)]
        else:
            raise ValueError("opto supports K = 2 or 3")
        if lvl or hist:
            spec[0] = ("attack_ms", 1.0, 1000.0)     # the base time constant is divided by the refinements
        if dose:
            spec.append(("k_dose", 1e-3, 100.0))
        if lvl:
            spec.append(("k_lvl", 1e-3, 30.0))
        if hist:
            spec.append(("k_hist", 1e-3, 50.0))
        if creep:
            spec.append(("c_creep", 1e-3, 1.0))
        if lin:
            spec.append(("r_lin_db_s", 0.05, 100.0))
        if mid and not hist:
            raise ValueError("mid needs hist")
        name = (f"opto K={k}" + (" max" if maxc else "") + (" +dose" if dose else "") + (" +lvl" if lvl else "")
                + (" +hist" if hist else "") + (" +histmid" if mid else "") + (" +creep" if creep else "")
                + (" +lin" if lin else ""))
        return Variant(name, "opto", k, dose, lvl, hist, creep, mid, maxc, lin, [s[0] for s in spec],
                       [math.log(s[1]) for s in spec], [math.log(s[2]) for s in spec])
    if kind == "single":
        spec = [("attack_ms", 1.0, 300.0), ("release_ms", 5.0, 20000.0)]
        name = "single exponential"
    elif kind == "combined":
        spec = [("attack_ms", 1.0, 300.0), ("release_ms", 5.0, 1.0e6), ("release_lin_db_s", 0.01, 2000.0)]
        name = "combined release-shape law"
    elif kind == "dual":
        spec = [("attack_ms", 1.0, 300.0), ("fast_ms", 5.0, 500.0), ("slow_ms", 50.0, 20000.0),
                ("frac", 0.02, 0.98)]
        name = "dual (fast/slow, shared attack)"
    else:
        raise ValueError(kind)
    return Variant(name, kind, 1, False, False, False, False, False, False, False, [s[0] for s in spec],
                   [math.log(s[1]) for s in spec], [math.log(s[2]) for s in spec])


def unpack(v: Variant, x: np.ndarray) -> dict[str, float]:
    return {n: float(math.exp(xi)) for n, xi in zip(v.names, x)}


def opto_branches(v: Variant, d: dict[str, float]) -> tuple[list[float], list[float], list[float]]:
    """(weights, charge_ms, release_ms) of an opto variant from its parameter dict."""
    if v.maxc:
        w = [d["w1"], d["w2"]]
        tc = [d["attack_ms"], d["tau_c2_ms"]]
        tr = [d["tau_r1_ms"], d["tau_r2_ms"]]
    elif v.k == 2:
        w = [1.0 - d["w2"], d["w2"]]
        tc = [d["attack_ms"], d["tau_c2_ms"]]
        tr = [d["tau_r1_ms"], d["tau_r2_ms"]]
    else:
        w3 = d["f3"]
        w2 = (1.0 - w3) * d["f2"]
        w = [1.0 - w2 - w3, w2, w3]
        tc = [d["attack_ms"], d["tau_c2_ms"], d["tau_c3_ms"]]
        tr = [d["tau_r1_ms"], d["tau_r2_ms"], d["tau_r3_ms"]]
    return w, tc, tr


def predict(v: Variant, sim: Sim, d: dict[str, float]) -> np.ndarray:
    if v.kind == "opto":
        w, tc, tr = opto_branches(v, d)
        return predict_opto(sim, w, tc, tr, d.get("k_dose", 0.0), d.get("k_lvl", 0.0),
                            d.get("k_hist", 0.0), v.mid, d.get("c_creep", 0.0), v.maxc,
                            d.get("r_lin_db_s", 0.0))
    if v.kind == "single":
        return predict_opto(sim, [1.0], [d["attack_ms"]], [d["release_ms"]], 0.0)
    if v.kind == "combined":
        return predict_combined(sim, d["attack_ms"], d["release_ms"], d["release_lin_db_s"])
    return predict_dual(sim, d["attack_ms"], d["fast_ms"], d["slow_ms"], d["frac"])


def to_params(v: Variant, d: dict[str, float], base: CompressorParams) -> CompressorParams:
    """Engine parameters (CompressorParams) for a fitted variant; static fields from ``base``."""
    p = copy.deepcopy(base)
    p.attack_ms = float(d["attack_ms"])
    p.hold_ms = 0.0
    if v.kind == "opto":
        w, tc, tr = opto_branches(v, d)
        p.release_mode = "opto"
        p.opto_weights = [float(x) for x in w]
        p.opto_charge_ms = [float(x) for x in tc]
        p.opto_release_ms = [float(x) for x in tr]
        p.opto_dose_k = float(d.get("k_dose", 0.0))
        p.opto_level_k = float(d.get("k_lvl", 0.0))
        p.opto_hist_k = float(d.get("k_hist", 0.0))
        p.opto_hist_mid = bool(v.mid)
        p.opto_creep = float(d.get("c_creep", 0.0))
        p.opto_combine = "max" if v.maxc else "sum"
        p.opto_lin_db_s = float(d.get("r_lin_db_s", 0.0))
        p.release_taus_ms = []
        p.release_lin_db_s = 0.0
    elif v.kind in ("single", "combined"):
        p.release_mode = "single"
        p.release_taus_ms = []
        p.release_ms = float(d["release_ms"])
        p.release_lin_db_s = float(d.get("release_lin_db_s", 0.0))
    else:
        p.release_mode = "dual"
        p.release_taus_ms = []
        p.release_fast_ms = float(d["fast_ms"])
        p.release_slow_ms = float(d["slow_ms"])
        p.release_fast_fraction = float(d["frac"])
    return p


# ---------------------------------------------------------------------------
# objective and search
# ---------------------------------------------------------------------------

WEIGHT_T0_S = 0.05
OBJECTIVES = ("rmse", "logtime_t90")
T90_MU = 1.0                 # dB^2 per (ln t90 ratio)^2 in the logtime_t90 objective
T90_MIN_GR_DB = 1.0          # measured cells with less GR at the burst end carry no t90


def t90_specs(tr: Trace) -> list[tuple[int, int, float]]:
    """(burst end index, tail length, measured t90 ms) of the matrix and gap-probe cells."""
    cells = {c["cell"]: c for c in tr.analysis["cells"]}
    specs = []
    for k, kind in enumerate(tr.seg_kind):
        if kind in ("burst", "probe_burst") and tr.seg_group[k] in ("matrix", "gap")                 and k + 1 < len(tr.seg_kind):
            c = cells.get(tr.seg_cell[k], {})
            t90, eg = c.get("t90_ms"), c.get("end_gr_db")
            if t90 and eg is not None and eg >= T90_MIN_GR_DB:
                specs.append((int(tr.seg_i0[k] + tr.seg_n[k]), int(tr.seg_n[k + 1]), float(t90)))
    return specs


def _t90_pred_ms(pred: np.ndarray, e: int, tail_n: int) -> float:
    g_end = float(np.mean(pred[max(0, e - 5):max(1, e - 1)]))
    hit = np.flatnonzero(pred[e:e + tail_n] <= 0.1 * g_end)
    return float(max(int(hit[0]) if hit.size else tail_n, 1))


class Problem:
    """One or more (trace, sim) pairs sharing the release parameters.

    ``weighting`` "rmse": plain GR RMSE over the samples (the brief's objective).
    "logtime_t90": each sample is weighted 1 / (time since the last level change + 50 ms),
    i.e. equal weight per octave after every transition, so the small slow
    components of the release (0.3-1 dB, seconds after a burst) count as much as the
    first 100 ms; plus ``T90_MU`` times the mean squared log ratio of predicted to
    measured t90 over the matrix and gap-probe cells. The value is
    sqrt(weighted MSE + T90_MU * mean ln^2) (dB-like).
    """

    def __init__(self, traces: list[Trace], sims: list[Sim], use_holdout: bool = False,
                 weighting: str = "rmse", mains: Optional[list["MainData"]] = None,
                 w_main: float = 1.0, w_pt: float = 1.0, t90_mu: float = T90_MU):
        if weighting not in OBJECTIVES:
            raise ValueError(weighting)
        self.t90_mu = float(t90_mu)
        self.traces = traces
        self.sims = sims
        self.mains = list(mains or [])
        self.w_main = float(w_main)
        self.w_pt = float(w_pt)
        self.weighting = weighting
        self.idx = [t.holdout_idx if use_holdout else t.train_idx for t in traces]
        self.specs = [t90_specs(t) for t in traces] if weighting == "logtime_t90" else [[] for _ in traces]
        if weighting == "logtime_t90":
            self.w = [1.0 / (t.since_s[ix] + WEIGHT_T0_S) for t, ix in zip(traces, self.idx)]
        else:
            self.w = [None] * len(traces)

    def rmse(self, v: Variant, d: dict[str, float]) -> float:
        num = den = 0.0
        ln2 = 0.0
        cnt = 0
        for tr, sim, ix, w, specs in zip(self.traces, self.sims, self.idx, self.w, self.specs):
            pred = predict(v, sim, d)
            e = pred[ix] - tr.gr[ix]
            if w is None:
                num += float(np.dot(e, e))
                den += float(ix.size)
            else:
                num += float(np.dot(w, e * e))
                den += float(w.sum())
            for ee, tn, t90m in specs:
                ln2 += math.log(_t90_pred_ms(pred, ee, tn) / t90m) ** 2
                cnt += 1
        mse = num / max(den, 1e-12)
        if cnt:
            mse += self.t90_mu * ln2 / cnt
        for md in self.mains:
            mpred = predict(v, md.sim, d)
            e = mpred[md.idx] - md.gr[md.idx]
            mse += self.w_main * float(np.dot(md.w, e * e)) / md.wsum
            if md.pa.size:
                cs = np.concatenate(([0.0], np.cumsum(mpred)))
                pe = (cs[md.pb] - cs[md.pa]) / (md.pb - md.pa) - md.pval
                mse += self.w_pt * float(np.mean(pe * pe))
        return math.sqrt(mse)


def optimise(v: Variant, prob: Problem, rng: np.random.Generator, n_rand: int = 2500,
             n_starts: int = 8, nm_iter: int = 700, log: Optional[Callable[[str], None]] = None,
             extra_starts: Optional[list[np.ndarray]] = None) -> tuple[np.ndarray, float, int]:
    """Random multistart in log space + Nelder-Mead polishing. Returns (x, rmse, evaluations).

    ``extra_starts`` (log-parameter vectors, e.g. the fit of a nested simpler variant) are
    polished in addition to the best random points and compete for the result.
    """
    lo, hi = np.array(v.lo), np.array(v.hi)
    dim = lo.size
    evals = 0

    def f(x: np.ndarray) -> float:
        nonlocal evals
        evals += 1
        return prob.rmse(v, unpack(v, x))

    xs = lo + rng.random((n_rand, dim)) * (hi - lo)
    vals = np.array([f(x) for x in xs])
    order = np.argsort(vals)
    starts: list[np.ndarray] = []
    for i in order:
        if all(np.max(np.abs(xs[i] - s) / (hi - lo)) > 0.08 for s in starts):
            starts.append(xs[i])
        if len(starts) >= n_starts:
            break
    best_x, best_f = xs[order[0]], float(vals[order[0]])
    steps = 0.12 * (hi - lo)
    for x0 in (extra_starts or []):
        x0 = np.clip(np.asarray(x0, dtype=np.float64), lo, hi)
        fx0 = f(x0)
        if fx0 < best_f:
            best_x, best_f = x0, fx0
    starts = [np.clip(np.asarray(x0, dtype=np.float64), lo, hi) for x0 in (extra_starts or [])] + starts
    for x0 in starts:
        x, fx = _nelder_mead(f, x0, steps, lo, hi, max_iter=nm_iter)
        x, fx = _nelder_mead(f, x, 0.3 * steps, lo, hi, max_iter=nm_iter)
        if fx < best_f:
            best_x, best_f = x, fx
        if log:
            log(f"    start -> {fx:.4f}")
    return best_x, best_f, evals


def bound_flags(v: Variant, x: np.ndarray) -> list[str]:
    flags = []
    for n, xi, lo, hi in zip(v.names, x, v.lo, v.hi):
        frac = (xi - lo) / (hi - lo)
        if frac < 0.01:
            flags.append(f"{n} at lower bound ({math.exp(lo):g})")
        elif frac > 0.99:
            flags.append(f"{n} at upper bound ({math.exp(hi):g})")
    return flags


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

def _rmse(pred: np.ndarray, tr: Any, idx: np.ndarray) -> Optional[float]:
    if idx.size == 0:
        return None
    e = pred[idx] - tr.gr[idx]
    return float(math.sqrt(float(np.mean(e * e))))


def group_rmse(pred: np.ndarray, tr: Trace) -> dict[str, float]:
    groups = np.array([g or "" for g in tr.seg_group])[tr.seg_of]
    out = {}
    for g in ("matrix", "gap", "train", "step", "ladder", "transient", "random"):
        idx = np.concatenate([tr.train_idx, tr.holdout_idx])
        idx = idx[groups[idx] == g]
        r = _rmse(pred, tr, idx)
        if r is not None:
            out[g] = r
    return out


def _gend(pred: np.ndarray, e: int) -> float:
    """Mean GR 5..2 ms before step ``e`` (the burst-end window of the dynamics analysis)."""
    return float(np.mean(pred[max(0, e - 5):max(1, e - 1)]))


def _buildup(ends: Optional[list]) -> Optional[float]:
    if not ends or len(ends) < 2 or ends[0] is None or ends[-1] is None:
        return None
    return float(ends[-1] - ends[0])


def cell_tables(pred: np.ndarray, tr: Trace) -> dict[str, Any]:
    """t50/t90 (ms, first crossing after the burst end) and end GR per matrix / gap cell,
    train build-up; measured values are those of the analyze-dynamics result."""
    cells = {c["cell"]: c for c in tr.analysis["cells"]}
    rows = []
    train_ends: dict[str, list[float]] = {}
    train_ends_meas: dict[str, list[float]] = {}
    for k, kind in enumerate(tr.seg_kind):
        grp = tr.seg_group[k]
        a, m = int(tr.seg_i0[k]), int(tr.seg_n[k])
        e = a + m
        if kind in ("burst", "probe_burst") and grp in ("matrix", "gap"):
            nxt = k + 1
            tail_n = int(tr.seg_n[nxt]) if nxt < len(tr.seg_kind) else 0
            after = pred[e:e + tail_n]
            g_end = _gend(pred, e)
            rt = recovery_times(after, GRID_HZ, g_end)
            mrt = recovery_times(np.nan_to_num(tr.gr[e:e + tail_n], nan=0.0), GRID_HZ, _gend(np.nan_to_num(tr.gr), e))
            c = cells.get(tr.seg_cell[k], {})
            rows.append({
                "cell": tr.seg_cell[k], "group": grp, "level_db": float(tr.seg_level[k] - SINE_CREST_DB),
                "burst_ms": m,
                "end_gr_meas": c.get("end_gr_db"), "end_gr_pred": g_end,
                "t50_meas": c.get("t50_ms"), "t50_pred": rt["t50_ms"],
                "t90_meas": c.get("t90_ms"), "t90_pred": rt["t90_ms"],
                "t90_meas_trace": mrt["t90_ms"],
                "gap_s": c.get("gap_s"),
            })
        if kind == "train_burst":
            train_ends.setdefault(tr.seg_cell[k], []).append(_gend(pred, e))
            train_ends_meas.setdefault(tr.seg_cell[k], []).append(_gend(np.nan_to_num(tr.gr), e))
    trains = []
    for cid, ends in train_ends.items():
        me = train_ends_meas[cid]
        trains.append({"cell": cid, "buildup_pred": ends[-1] - ends[0],
                       "buildup_meas": me[-1] - me[0],
                       "buildup_meas_analysis": _buildup(cells.get(cid, {}).get("train", {}).get("end_gr_db")),
                       "end_gr_pred": ends, "end_gr_meas": me})
    return {"cells": rows, "trains": trains}


def info_criteria(mse: float, n_samples: int, k: int) -> dict[str, float]:
    """BIC/AIC on the training MSE with n_eff = n_samples * 1 ms / 50 ms effective samples."""
    n_eff = max(n_samples * DT / DECORRELATION_S, 2.0 * k + 2.0)
    ll = n_eff * math.log(max(mse, 1e-12))
    return {"n_eff": n_eff, "bic": ll + k * math.log(n_eff), "aic": ll + 2.0 * k}


def t90_log_error(pred: np.ndarray, tr: Trace) -> dict[str, Any]:
    """Mean absolute ln(t90 pred / t90 meas) over the cells with a measured t90."""
    specs = t90_specs(tr)
    if not specs:
        return {"mean_abs_ln": None, "max_abs_ln": None, "n": 0}
    r = [abs(math.log(_t90_pred_ms(pred, e, n) / t)) for e, n, t in specs]
    return {"mean_abs_ln": float(np.mean(r)), "max_abs_ln": float(np.max(r)), "n": len(r)}


def evaluate(v: Variant, x: np.ndarray, tr: Trace, sim: Sim) -> dict[str, Any]:
    d = unpack(v, x)
    pred = predict(v, sim, d)
    tr_rmse = _rmse(pred, tr, tr.train_idx)
    ic = info_criteria(tr_rmse ** 2, int(tr.train_idx.size), v.n_params)
    wts = 1.0 / (tr.since_s[tr.train_idx] + WEIGHT_T0_S)
    e = pred[tr.train_idx] - tr.gr[tr.train_idx]
    return {
        "params": d, "n_params": v.n_params, "flags": bound_flags(v, x),
        "train_rmse_db": tr_rmse, "holdout_rmse_db": _rmse(pred, tr, tr.holdout_idx),
        "train_logtime_rmse_db": float(math.sqrt(float(np.dot(wts, e * e) / wts.sum()))),
        "t90_error": t90_log_error(pred, tr),
        "group_rmse_db": group_rmse(pred, tr), "tables": cell_tables(pred, tr), **ic,
    }


# ---------------------------------------------------------------------------
# audio-rate cross-check
# ---------------------------------------------------------------------------

def control_rate_agreement(p: CompressorParams, tr: Trace, probe_wav: str | Path,
                           seconds: float = 0.0) -> dict[str, float]:
    """RMS GR difference (dB) between UniversalCompressor at the probe's rate and the
    control-rate simulation fed with the measured input level trace.

    The control-rate side runs ``simulate_dynamics`` with the sine detector offset.
    Values are compared at the 1 ms grid, excluding 5 ms around level transitions.
    ``seconds`` > 0 limits the run to that much of the trace (from the start).
    """
    audio, sr = read_wav(probe_wav)
    step = int(round(sr * DT))
    s_t0 = int(round(tr.t0_s * sr))
    n = tr.n if seconds <= 0 else min(tr.n, int(seconds * GRID_HZ))
    x = audio[s_t0:s_t0 + n * step, :1]
    model = UniversalCompressor(p, sr, 1)
    _, gr = model.process(x, record_gr=True)
    gr_audio = gr[::step, 0][:n]
    off = sine_detector_offset_db(p, sr)
    levels = tr.level_db[:n].tolist()
    gr_ctl = simulate_dynamics(levels, p, GRID_HZ, level_offset_db=off)[:gr_audio.size]
    mask = np.zeros(gr_audio.size, dtype=bool)
    mask[tr.train_idx[tr.train_idx < gr_audio.size]] = True
    mask[tr.holdout_idx[tr.holdout_idx < gr_audio.size]] = True
    mask &= np.isfinite(tr.level_db[:gr_audio.size]) & (tr.level_db[:gr_audio.size] > SILENCE_DB + 1)
    e = (gr_ctl - gr_audio)[mask]
    return {"rms_db": float(math.sqrt(float(np.mean(e * e)))), "max_db": float(np.max(np.abs(e))),
            "samples": int(mask.sum()), "detector_offset_db": off}


PARTIAL_DROP_DB = 3.0               # a random piece this far below the previous one is a release ...
PARTIAL_END_GR_DB = 1.0             # ... partial when the measured GR at its end is above this, else full
PARTIAL_END_STEPS = 10              # the end GR is the median of the last 10 ms of the piece


def release_windows(tr: Trace) -> tuple[np.ndarray, np.ndarray]:
    """``(partial, full)`` boolean grid masks of the release windows of a dynamics trace.

    Partial release: the release ends at a level that still compresses, where a feedback loop
    approaches the new equilibrium (1 + k) times faster than a feed-forward detector (k = 1 - 1/R),
    so the two topologies differ. Windows: every ``ladder_b`` segment, the ``step_b`` segment of the
    cell ``step_down``, and every ``random_seq`` piece whose level is at least ``PARTIAL_DROP_DB``
    below the previous piece's. Each of them counts as partial only when its MEASURED GR at its end
    (median of its last 10 ms, measured gain-change units) is above ``PARTIAL_END_GR_DB``: a ladder hold
    or step B that does not compress (a model-free probe's level can sit below the unit's threshold) is
    not a partial release.
    Full release (the contrast): the ``tail`` right after a ``ladder_b``, and every window above that
    ends at or below ``PARTIAL_END_GR_DB`` (the loop gain is 0 there, a feedback loop releases at its raw
    time constant). The windows are whole segments; the caller applies its sample mask."""
    n = tr.n
    part = np.zeros(n, dtype=bool)
    full = np.zeros(n, dtype=bool)
    unit = float(getattr(tr, "gr_unit", 1.0))
    for k, kind in enumerate(tr.seg_kind):
        a, m = int(tr.seg_i0[k]), int(tr.seg_n[k])
        if kind == "tail" and k > 0 and tr.seg_kind[k - 1] == "ladder_b":
            full[a:a + m] = True
            continue
        candidate = (kind == "ladder_b" or (kind == "step_b" and tr.seg_cell[k] == "step_down")
                     or (kind == "random_seq" and k > 0 and tr.seg_kind[k - 1] == "random_seq"
                         and float(tr.seg_level[k - 1]) - float(tr.seg_level[k]) >= PARTIAL_DROP_DB - 1e-9))
        if not candidate:
            continue
        g = np.asarray(tr.gr[a + max(0, m - PARTIAL_END_STEPS):a + m], dtype=np.float64) * unit
        g = g[np.isfinite(g)]
        if g.size == 0:
            continue
        if float(np.median(g)) > PARTIAL_END_GR_DB:
            part[a:a + m] = True
        else:
            full[a:a + m] = True
    return part, full


def closed_loop_validation(p: CompressorParams, tr: Trace, probe_wav: str | Path,
                           seconds: float = 0.0) -> dict[str, Any]:
    """GR RMSE (dB) of the free-running audio-rate model against the MEASURED GR of a dynamics trace.

    ``UniversalCompressor`` renders the probe in its own topology (a feedback model runs its closed
    loop, so a teacher-forcing bias of the fit shows up here); its GR is read on the 1 ms grid and
    compared with ``tr.gr`` over the trained and held-out samples (5 ms around level transitions
    and silent gaps excluded). Revision 10: the topology decision of the finalize.

    Units: the model's GR (``record_gr``) is the gain-CELL GR, the lock-in GR is the gain CHANGE, ``cell *
    (1 - auto_makeup)``. The comparison is made in cell units (``to_cell_units``, which the fit data are
    in as well) and the error is reported in measured gain-change units (``* tr.gr_unit``), so the
    scores of a feed-forward and a feedback fit of the same take are comparable.

    Besides the whole-take figures the result holds ``partial_rms_db`` / ``partial_samples`` (same units
    and sample mask) over the partial-release windows of the trace and ``full_rms_db`` / ``full_samples``
    over the contrasting full releases (``release_windows``; the windows come from the trace segments
    that carry the manifest's ladder / step / random pieces, so no extra argument is needed). A trace
    without such segments gets ``None`` / 0. Where the topologies differ: a feedback loop and a
    feed-forward compressor are equivalent while the output stays above threshold (ratio R' and time
    constants / (2 - 1/R)), and differ when a release ends still compressing (partial) or below
    threshold (full)."""
    tr = to_cell_units(tr, p)
    unit = float(tr.gr_unit)
    audio, sr = read_wav(probe_wav)
    step = int(round(sr * DT))
    s_t0 = int(round(tr.t0_s * sr))
    n = tr.n if seconds <= 0 else min(tr.n, int(seconds * GRID_HZ))
    x = audio[s_t0:s_t0 + n * step, :1]
    _, gr = UniversalCompressor(p, sr, 1).process(x, record_gr=True)
    gr_audio = gr[::step, 0][:n]
    m = gr_audio.size
    mask = np.zeros(m, dtype=bool)
    mask[tr.train_idx[tr.train_idx < m]] = True
    mask[tr.holdout_idx[tr.holdout_idx < m]] = True
    mask &= np.isfinite(tr.gr[:m]) & np.isfinite(tr.level_db[:m]) & (tr.level_db[:m] > SILENCE_DB + 1)
    e = (gr_audio - tr.gr[:m])[mask] * unit
    if e.size == 0:
        return {"rms_db": None, "bias_db": None, "max_db": None, "samples": 0,
                "partial_rms_db": None, "partial_samples": 0, "full_rms_db": None, "full_samples": 0}
    res = {"rms_db": float(math.sqrt(float(np.mean(e * e)))), "bias_db": float(np.mean(e)),
           "max_db": float(np.max(np.abs(e))), "samples": int(e.size)}
    part, full = release_windows(tr)
    err_all = (gr_audio - tr.gr[:m]) * unit
    for name, win in (("partial", part), ("full", full)):
        ew = err_all[mask & win[:m]]
        res[name + "_rms_db"] = float(math.sqrt(float(np.mean(ew * ew)))) if ew.size else None
        res[name + "_samples"] = int(ew.size)
    hold = np.zeros(m, dtype=bool)
    hold[tr.holdout_idx[tr.holdout_idx < m]] = True
    eh = ((gr_audio - tr.gr[:m]) * unit)[mask & hold]
    res["holdout_rms_db"] = float(math.sqrt(float(np.mean(eh * eh)))) if eh.size else None
    res["holdout_samples"] = int(eh.size)
    return res


# ---------------------------------------------------------------------------
# closed-loop refinement of a teacher-forced feedback fit (Revision 10)
# ---------------------------------------------------------------------------

REFINE_LEAD_STEPS = 30              # rested steps before a snippet (the measured baseline is taken there)
REFINE_TAIL_STEPS = 1500            # the release after the last active segment of a snippet
REFINE_MAX_STEPS = 45000            # snippets are thinned (evenly) to about this many steps
REFINE_ACTIVE_DB = 3.0              # a segment is active when its level is this far above the rest level
REFINE_BOUND = 3.5                  # |ln scale factor| limit of the search around the teacher-forced fit
REFINE_FRACTION = 0.25              # soft target: share of a fit budget (the refinement ADDS this time) ...
REFINE_MIN_EVALS = 100              # ... but it runs at least this many evaluations (synthetic units need 90-116) ...
REFINE_HARD_FRACTION = 1.0          # ... and never longer than this share of the fit budget
REFINE_TICK_FRACTION = 0.6          # expected extra time of a feedback fit, for the progress ticker
_REFINE_GROUPS = (("attack_ms",), ("tau_c",), ("tau_r", "release_ms", "fast_ms", "slow_ms"))


def refine_snippets(tr: Trace) -> list[tuple[int, int]]:
    """``(a, b)`` grid windows for the free-running refinement: every run of consecutive active
    (driving) segments of the trained groups with ``REFINE_LEAD_STEPS`` rested steps before and the
    release after it, thinned evenly to about ``REFINE_MAX_STEPS`` steps. The loop state starts at rest in
    each window; the rested tails of the capture make that true to within the slow components."""
    rest = [float(tr.seg_level[k]) for k, kind in enumerate(tr.seg_kind)
            if kind in ("tail", "ref_tail", "initial_rest") and tr.seg_level[k] > SILENCE_DB + 1e-9]
    rest_db = float(np.median(rest)) if rest else SILENCE_DB
    groups = np.array([g or "" for g in tr.seg_group])
    kinds = np.array(tr.seg_kind)
    active = ((tr.seg_level > rest_db + REFINE_ACTIVE_DB) & (groups != "random") & ~np.isin(kinds, EXCLUDED_KINDS))
    snips: list[tuple[int, int]] = []
    k, ns = 0, len(tr.seg_i0)
    while k < ns:
        if not active[k]:
            k += 1
            continue
        j = k
        while j + 1 < ns and active[j + 1]:
            j += 1
        a = max(0, int(tr.seg_i0[k]) - REFINE_LEAD_STEPS)
        b = min(tr.n, int(tr.seg_i0[j] + tr.seg_n[j]) + REFINE_TAIL_STEPS)
        if b - a > 10:
            snips.append((a, b))
        k = j + 1
    total = sum(b - a for a, b in snips)
    if total > REFINE_MAX_STEPS and snips:
        keep = max(1, int(round(len(snips) * REFINE_MAX_STEPS / total)))
        pick = np.unique(np.round(np.linspace(0, len(snips) - 1, keep)).astype(int))
        snips = [snips[i] for i in pick]
    return snips


def closed_loop_refine(v: Variant, x: np.ndarray, tr: Trace, static: CompressorParams, off: float,
                       seconds: float, log: Callable[[str], None] = lambda s: None,
                       min_evals: int = REFINE_MIN_EVALS, hard_seconds: Optional[float] = None,
                       device: Any = None) -> dict[str, Any]:
    """Free-running refinement of the time constants of a teacher-forced FEEDBACK fit.

    Teacher forcing feeds the detector the measured GR, i.e. one constant static target per segment. The
    real loop pulls the gain back against the target while it charges, so the fitted time constants come out
    about ``1 / (1 + slope)`` too short. Here the model runs its own loop (``simulate_dynamics``, control
    rate, warm-started from ``x``) on ``refine_snippets`` of the trace and is scored against the measured
    GR (gain-cell units, ``to_cell_units``; weights 1 / (time since the last level change + 50 ms), the
    transient-weighted score of the fit objective, train samples only, the measured rest value at the
    start of a snippet subtracted).

    Search: Nelder-Mead over the log scale factors of up to three groups of time constants (attack, the
    slower charge constants, the releases), each limited to +-``REFINE_BOUND`` and to the variant bounds,
    until it converges (Nelder-Mead tolerance). ``seconds`` is a soft target: the search goes on past it
    until ``min_evals`` evaluations are done, and stops at ``hard_seconds`` (default
    ``REFINE_HARD_FRACTION`` x 4 x ``seconds``) at the latest. The refinement therefore ADDS time to a fit. The result is kept only when it beats the teacher-forced fit on the same
    score. Returns ``{"x", "applied", "before", "after", "evals", "seconds", "snippet_steps", ...}``
    (before / after: weighted RMSE, dB, cell units). Pass the variant's ``x`` unchanged when the budget
    is too small for a single evaluation.

    ``device`` (a torch device spec, ``"auto"``) runs the batched GPU search of
    ``dynamics_torch.closed_loop_refine`` instead (same snippets, score and result dictionary; a shrinking
    grid search in place of Nelder-Mead). ``None`` (the default) keeps this numpy path."""
    if device is not None:
        from .dynamics_torch import closed_loop_refine as _batched
        return _batched(v, x, tr, static, off, seconds, log=log, min_evals=min_evals,
                        hard_seconds=hard_seconds, device=device)
    t_start = time.time()
    snips = refine_snippets(tr)
    steps = sum(b - a for a, b in snips)
    groups: list[list[int]] = []
    for pref in _REFINE_GROUPS:
        idx = [i for i, n in enumerate(v.names) if any(n == q or (q.startswith("tau_") and n.startswith(q)) for q in pref)]
        if idx:
            groups.append(idx)
    out: dict[str, Any] = {"x": np.asarray(x, dtype=np.float64).copy(), "applied": False, "before": None,
                           "after": None, "evals": 0, "seconds": 0.0, "snippet_steps": int(steps),
                           "snippets": len(snips), "groups": len(groups)}
    if not snips or not groups or seconds <= 0.0:
        return out
    ok = np.zeros(tr.n, dtype=bool)
    ok[tr.train_idx] = True
    ref = []
    for a, b in snips:
        pre = tr.gr[max(0, a - 25):max(a - 5, 1)] if a > 5 else np.zeros(0)
        pre = pre[np.isfinite(pre)]
        base = float(np.mean(pre)) if pre.size else 0.0
        m = ok[a:b] & np.isfinite(tr.gr[a:b])
        w = np.where(m, 1.0 / (tr.since_s[a:b] + WEIGHT_T0_S), 0.0)
        ref.append((a, b, np.nan_to_num(tr.gr[a:b] - base, nan=0.0), w))
    wsum = sum(float(w.sum()) for *_, w in ref)
    if wsum <= 0.0:
        return out
    levels = [tr.level_db[a:b].tolist() for a, b in snips]
    lo_v, hi_v = np.array(v.lo), np.array(v.hi)
    x0 = np.asarray(x, dtype=np.float64)
    soft = t_start + float(seconds)
    hard = t_start + float(hard_seconds if hard_seconds is not None else 4.0 * REFINE_HARD_FRACTION * seconds)

    class _Out(Exception):
        pass

    def at(z: np.ndarray) -> np.ndarray:
        xn = x0.copy()
        for g, zz in zip(groups, z):
            xn[g] = x0[g] + zz
        return np.minimum(np.maximum(xn, lo_v), hi_v)

    state = {"evals": 0, "best": (float("inf"), x0)}

    def score(xn: np.ndarray) -> float:
        p = to_params(v, unpack(v, xn), static)
        num = 0.0
        for (a, b, gm, w), lv in zip(ref, levels):
            gs = simulate_dynamics(lv, p, GRID_HZ, level_offset_db=off)
            e = gs - gm
            num += float(np.dot(w, e * e))
        return math.sqrt(num / wsum)

    def f(z: np.ndarray) -> float:
        now = time.time()
        if state["evals"] >= 1 and (now > hard or (now > soft and state["evals"] >= min_evals)):
            raise _Out()
        xn = at(z)
        val = score(xn)
        state["evals"] += 1
        if val < state["best"][0]:
            state["best"] = (val, xn)
        return val

    zero = np.zeros(len(groups))
    try:
        before = f(zero)
        t_eval = (time.time() - t_start)
        log(f"  closed-loop refinement: {len(snips)} snippets, {steps} steps, {t_eval:.1f} s per evaluation, "
            f"soft budget {seconds:.0f} s, at least {min_evals} evaluations, "
            f"at most {hard - t_start:.0f} s; teacher-forced fit scores {before:.3f} dB")
        if time.time() + t_eval < hard:
            _nelder_mead(f, zero, np.full(len(groups), 0.3), np.full(len(groups), -REFINE_BOUND),
                         np.full(len(groups), REFINE_BOUND), max_iter=200, tol=1e-6)
    except _Out:
        pass
    best, xb = state["best"]
    out.update(before=float(before), after=float(best), evals=int(state["evals"]), seconds=time.time() - t_start)
    if best < before - 1e-9:
        out.update(x=np.asarray(xb, dtype=np.float64), applied=True)
    log(f"  closed-loop refinement: {before:.3f} -> {best:.3f} dB in {state['evals']} evaluations, "
        f"{out['seconds']:.0f} s ({'kept' if out['applied'] else 'teacher-forced fit kept'})")
    return out


# ---------------------------------------------------------------------------
# main-probe: predicted release time constants and validation
# ---------------------------------------------------------------------------

def main_probe_release_taus(p: CompressorParams, session_dir: str | Path) -> list[dict[str, Any]]:
    """Dominant release tau of the main probe's release bursts as the analysis measures it
    (smoothed tail, two-term multi-exponential fit), applied to the model's own GR."""
    mdir = Path(session_dir) / "01_main"
    manifest = json.loads((mdir / "probe.json").read_text(encoding="utf-8"))
    audio, sr = read_wav(mdir / "probe.wav")
    x = np.ascontiguousarray(audio[:, :1])
    model = UniversalCompressor(p, sr, 1)
    _, gr = model.process(x, record_gr=True)
    gr = gr[:, 0]
    bursts = [s for s in manifest["segments"] if s["kind"] == "release_burst"]
    tails = [s for s in manifest["segments"] if s["kind"] == "release_tail"]
    meas = {}
    try:
        res = json.loads((mdir / "analysis" / "analysis.json").read_text(encoding="utf-8"))
        meas = {r["burst_ms"]: r for r in res["release"]["tests"]}
    except (OSError, KeyError):
        pass
    rows = []
    for b, tl in zip(bursts, tails):
        a = int(round(tl["start"] * sr))
        z = int(round((tl["start"] + tl["duration"]) * sr))
        nb = int(round(b["duration"] * sr))
        b_end = int(round(b["start"] * sr)) + nb
        y = smooth(gr[a:z], max(3, int(0.005 * sr) | 1))
        n_inf = max(4, y.size // 5)
        sig = y - float(np.median(y[-n_inf:]))
        t = np.arange(sig.size, dtype=np.float64) / sr
        fit = fit_multiexp(t, np.maximum(sig, 0.0), max_terms=2, min_tau_s=0.005, max_tau_s=12.0)
        taus, amps = fit["taus_ms"], fit["amplitudes_db"]
        dom = float(taus[int(np.argmax(amps))]) if taus and amps else 0.0
        peak = float(np.max(np.maximum(sig, 0.0)))
        t90 = float(np.argmax(sig <= 0.1 * peak) / sr * 1000.0) if peak > 0.2 else None
        mrow = meas.get(b.get("duration_ms"), {})
        rows.append({
            "burst_ms": b.get("duration_ms"),
            "gr_end_pred_db": float(np.median(gr[b_end - int(0.02 * sr):b_end])),
            "gr_end_meas_db": mrow.get("gr_start_db"),
            "dominant_tau_pred_ms": dom, "dominant_tau_meas_ms": mrow.get("dominant_tau_ms"),
            "taus_pred_ms": taus, "t90_pred_ms": t90,
        })
    return rows


def main_probe_validation(p: CompressorParams, session_dir: str | Path) -> dict[str, Any]:
    """Full-probe validation exactly as ``analysis.revalidate_analysis`` does it, for ``p``."""
    from .analysis import load_analysis, load_capture, _validate_model
    mdir = Path(session_dir) / "01_main"
    result = load_analysis(mdir / "analysis" / "analysis.json")
    cap = load_capture(mdir / "probe.wav", mdir / "recorded.wav", mdir / "probe.json")
    v = _validate_model(p, cap, max_seconds=0.0, measurements=result)
    seg = v.get("segments", {})
    return {
        "corr": v.get("output_correlation"), "gr_rmse_db": v.get("gr_rmse_db"),
        "attack_rmse_db": seg.get("attack", {}).get("gr_rmse_db"),
        "release_rmse_db": seg.get("release", {}).get("gr_rmse_db"),
        "release_shape_rmse_db": seg.get("release", {}).get("shape_rmse_db"),
        "program_rmse_db": seg.get("program", {}).get("rmse_db"),
        "program_corr": seg.get("program", {}).get("corr"),
        "gr_max_error_db": v.get("gr_max_error_db"),
        "quality": v.get("quality"),
    }


# ---------------------------------------------------------------------------
# main-probe trace (steady carriers of 01_main): same recursion, per-segment targets from audio
# ---------------------------------------------------------------------------

MAIN_EXCLUDE_S = 0.003              # around segment starts (the lock-in window is 2 ms)
MAIN_PIECE_S = 0.1                  # hyst sweeps are cut into constant-target pieces of this length
MAIN_PLATEAU_FRAC = 0.35            # plateau window = last 35 % of a step (as the static analysis)
MAIN_BURST_END_MS = (3, 1)          # burst-end window: grid steps e-3 .. e-2
MAIN_GROUP = {"reference_tone": "ref", "static_step": "static", "knee_step": "knee", "crest": "crest",
              "attack_burst": "attack", "release_burst": "rel_burst", "release_tail": "rel_tail",
              "sc_tone": "sc", "hyst_sweep": "hyst", "dist_step": "dist", "gap": "gap"}
MAIN_TRAIN_GROUPS = ("static", "knee", "dist", "attack", "rel_burst", "rel_tail")
MAIN_NO_GR_KINDS = ("gap", "crest")
TARGET_LUT_STEP_DB = 0.02


def _target_lut(p: CompressorParams) -> tuple[np.ndarray, np.ndarray]:
    lv = np.arange(-140.0, 30.0 + 1e-9, TARGET_LUT_STEP_DB)
    return lv, np.array([target_gr(float(x), p) for x in lv])


def feedback_cell_signal(p: CompressorParams, y: np.ndarray, gr_db: np.ndarray) -> np.ndarray:
    """The gain-cell output a feedback detector reads, from the RECORDED output ``y``.

    Exact only for a unit whose output path is the gain cell and the makeup alone: output_stage "none",
    mix 1, GR distortion off and a neutral ``gr_scale`` (anything else sits between the gain cell and
    the recording and is not undone here). An ``auto_makeup`` near 1 is unidentifiable: the recorded
    level then no longer carries the GR (``|1 - auto| < 0.2`` falls back to ``ge = gr``).

    ``model.py`` renders ``y = dry * 10 ** ((-ge + makeup + auto * ge) / 20)`` (then the output stage)
    and feeds back ``dry * 10 ** (-ge / 20)``; hence ``cell = y * 10 ** (-(makeup + auto * ge) / 20)``
    with makeup = makeup_db + output_gain_db (the makeup, the auto makeup and the output-stage gain
    are removed, as in analysis.py's ``det = o - g0 - auto * gr``). ``gr_db`` is the measured GR per
    sample (gain change against the rested gain); ``ge = gr / (1 - auto)``."""
    auto = float(p.auto_makeup)
    denom = 1.0 - auto
    ge = np.asarray(gr_db, dtype=np.float64) / denom if abs(denom) >= 0.2 else np.asarray(gr_db, dtype=np.float64)
    mk = float(p.makeup_db) + float(p.output_gain_db)
    return np.asarray(y, dtype=np.float64) * 10.0 ** (-(mk + auto * ge) * 0.05)


def target_series(p: CompressorParams, x: np.ndarray, sr: int,
                  lut: Optional[tuple[np.ndarray, np.ndarray]] = None, cell: bool = False) -> np.ndarray:
    """Static target GR (dB) per sample: the audio-rate engine's sidechain filters and peak
    detector (mono, peak mode) followed by the static curve. Starts from rest.

    ``x`` is the signal at the detector input. Feed-forward: the probe (the input gain is applied
    here). Feedback: the gain-cell output (``cell=True``, see ``feedback_cell_signal``; the input
    gain is already in it); with ``cell=False`` a feedback ``p`` reads the probe, i.e. a GR of 0
    (used for the rested tail the 4 kHz reference gain is taken from)."""
    if p.detector != "peak":
        raise ValueError("target_series models the peak detector only")
    lv, tv = lut if lut is not None else _target_lut(p)
    filters = [Biquad(BiquadSpec(**f), sr) for f in p.sidechain_filters]
    pr = math.exp(-1.0 / max(p.detector_release_ms * 0.001 * sr, 1.0))
    opr = 1.0 - pr
    gain = 1.0 if cell else 10.0 ** (p.input_gain_db * 0.05)
    det = 0.0
    xs = (np.asarray(x, dtype=np.float64) * gain).tolist()
    d = [0.0] * len(xs)
    if len(filters) == 1:
        b0 = filters[0]
        for i, v in enumerate(xs):
            a = abs(b0.process(v))
            det = a if a >= det else pr * det + opr * a
            d[i] = det
    else:
        for i, v in enumerate(xs):
            for bq in filters:
                v = bq.process(v)
            a = abs(v)
            det = a if a >= det else pr * det + opr * a
            d[i] = det
    ldb = 20.0 * np.log10(np.maximum(np.asarray(d), 1e-9))
    return np.interp(ldb, lv, tv)


def segment_target(p: CompressorParams, x: np.ndarray, sr: int,
                   lut: Optional[tuple[np.ndarray, np.ndarray]] = None, cell: bool = False) -> float:
    """Static target (dB) of a steady segment ``x``: the mean of ``target_series`` over the last
    0.6 s of the segment without its first 0.1 s (shorter segments: without the first fifth)."""
    xs = np.asarray(x)[-int(0.6 * sr):]
    tg = target_series(p, xs, sr, lut, cell)
    skip = min(int(0.1 * sr), tg.size // 5)
    return float(np.mean(tg[skip:]))


@dataclass
class MainTrace:
    """Measured GR (carrier lock-in, 1 ms grid) and static targets of the main probe."""
    name: str
    t0_s: float
    sr: int
    gr: np.ndarray
    seg_i0: np.ndarray
    seg_n: np.ndarray
    seg_u: np.ndarray               # static target per segment (dB), through the model's own detector
    seg_kind: list[str]
    seg_group: list[str]
    seg_carrier: np.ndarray
    seg_level: np.ndarray           # RMS dBFS (None -> SILENCE_DB)
    seg_id: list[str]
    seg_start_s: np.ndarray
    seg_dur_s: np.ndarray
    g0: dict[str, float]
    analysis: dict[str, Any]
    manifest: dict[str, Any]
    train_idx: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    since_s: np.ndarray = field(default_factory=lambda: np.zeros(0))
    seg_of: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    gr_unit: float = 1.0            # 1 - auto_makeup when ``gr`` is in gain-cell units (see to_cell_units)

    @property
    def n(self) -> int:
        return int(self.gr.size)


def _main_table(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    segs = sorted(manifest["segments"], key=lambda s: s["start"])
    ref = next(s for s in segs if s["kind"] == "reference_tone")
    t0 = float(ref["start"])
    dist = [s for s in segs if s["kind"] == "dist_step"]
    t_end = max(float(s["start"]) + float(s["duration"]) for s in dist)
    rows: list[dict[str, Any]] = []
    for sg in segs:
        if sg["start"] < t0 - 1e-9 or sg["start"] >= t_end - 1e-9 or sg["kind"] not in MAIN_GROUP:
            continue
        kind = sg["kind"]
        lvl = sg.get("level_db")
        base = {"kind": kind, "group": MAIN_GROUP[kind], "carrier": float(sg.get("freq_hz", 1000.0)),
                "level": SILENCE_DB if (lvl is None or kind == "gap") else float(lvl), "id": sg["id"],
                "direction": sg.get("direction"), "duration_ms": sg.get("duration_ms")}
        if kind == "hyst_sweep":
            for q in range(int(round(sg["duration"] / MAIN_PIECE_S))):
                rows.append(dict(base, start=float(sg["start"]) + q * MAIN_PIECE_S, dur=MAIN_PIECE_S,
                                 piece=q, sweep_start=float(sg["start"]), sweep_dur=float(sg["duration"])))
        else:
            rows.append(dict(base, start=float(sg["start"]), dur=float(sg["duration"])))
    rows.append({"start": t_end, "kind": "end"})
    return rows


def _static_signature(static: CompressorParams) -> int:
    """crc32 of the static model. The topology is part of ``to_dict`` already; a feedback model (topology
    or output sidechain) also gets an explicit suffix, so the trace and fit caches of the two
    topologies never collide. Feed-forward signatures are unchanged."""
    raw = json.dumps(static.to_dict(), sort_keys=True).encode()
    if is_feedback(static):
        raw += b"|feedback"
    if cell_gr_unit(static) != 1.0:
        raw += b"|cellgr"       # the fit data are in gain-cell units (to_cell_units); auto_makeup 0 unchanged
    return zlib.crc32(raw)


def build_main_trace(session_dir: str | Path, name: str, static: CompressorParams,
                     scratch: Optional[str | Path] = None, log: Callable[[str], None] = lambda s: None,
                     *, probe_wav: Optional[str | Path] = None, recorded_wav: Optional[str | Path] = None,
                     manifest_path: Optional[str | Path] = None, analysis_path: Optional[str | Path] = None
                     ) -> MainTrace:
    """Lock-in GR at each segment's carrier and the static target of every segment of
    ``<session_dir>/01_main`` (aligned capture, as the analysis aligns it).

    GR = g0 - gain, with g0 the rested gain at the carrier: for 1 kHz (and the other
    carriers) the median gain over the last 3 s of the sub-threshold static steps (-48, -40,
    -32 dBFS), for 4 kHz the gain at the end of the release tail after the 50 ms burst plus
    that tail's own target (the tails are -30 dBFS, i.e. at the knee, target ~ 0). The target
    of each segment is the mean of the model's sidechain-filter + peak-detector + static
    curve output over the segment's last 0.5 s (hyst sweeps: per 100 ms piece), computed on
    the actual probe audio, i.e. per carrier and waveform.

    A wizard reference take (``main`` or ``main_long`` probe) is given by ``probe_wav`` /
    ``recorded_wav`` / ``manifest_path`` / ``analysis_path`` (its ``analysis/analysis.json``);
    ``session_dir`` is then unused. ``name`` keys the cache file (``maintrace_<name>.npz``).
    """
    from .analysis import load_capture
    mdir = Path(session_dir) / "01_main"
    manifest_path = Path(manifest_path) if manifest_path else mdir / "probe.json"
    probe_wav = Path(probe_wav) if probe_wav else mdir / "probe.wav"
    recorded_wav = Path(recorded_wav) if recorded_wav else mdir / "recorded.wav"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    analysis = json.loads((Path(analysis_path) if analysis_path
                           else mdir / "analysis" / "analysis.json").read_text(encoding="utf-8"))
    sr = int(manifest["sample_rate"])
    step = int(round(sr * DT))
    table = _main_table(manifest)
    t0 = float(table[0]["start"])
    s_t0 = int(round(t0 * sr))
    i0 = np.array([int(round((t["start"] - t0) / DT)) for t in table], dtype=np.int64)
    seg_n = np.diff(i0)
    rows = table[:-1]
    n = int(i0[-1])
    sig = _static_signature(static)
    cache = None
    z = None
    if scratch is not None:
        Path(scratch).mkdir(parents=True, exist_ok=True)
        cache = Path(scratch) / f"maintrace_{name}.npz"
        if cache.exists():
            z = np.load(cache)
            if int(z["sig"]) != sig or z["gr"].size != n or z["u"].size != len(rows):
                z = None
    if z is not None:
        gr, u, g0 = z["gr"], z["u"], {"1000": float(z["g0_1k"]), "4000": float(z["g0_4k"])}
    else:
        log(f"main trace {name}: loading capture")
        cap = load_capture(probe_wav, recorded_wav, manifest_path)
        probe, proc = cap.probe[:, 0], cap.processed[:, 0]
        lut = _target_lut(static)
        u = np.zeros(len(rows))
        fb = is_feedback(static)
        # Feedback: the targets come from the gain-cell output, which needs the measured GR, so they are
        # computed after the lock-in below. Only the rested 4 kHz tail needs one before: its target is
        # taken at a GR of 0 (it sits at the knee).
        t4_row = next(k for k, r in enumerate(rows) if r["kind"] == "release_tail") if fb else -1
        log(f"main trace {name}: segment targets")
        for k, r in enumerate(rows):
            a = int(round(r["start"] * sr))
            b = int(round((r["start"] + r["dur"]) * sr))
            r["a"], r["b"] = a, b
            if r["kind"] == "gap" or r["kind"] == "end":
                continue
            if fb and k != t4_row:
                continue
            if r["kind"] == "hyst_sweep":
                if r["piece"] == 0:
                    a0 = int(round(r["sweep_start"] * sr))
                    b0 = int(round((r["sweep_start"] + r["sweep_dur"]) * sr))
                    tg = target_series(static, probe[a0:b0], sr, lut)
                    plen = int(round(MAIN_PIECE_S * sr))
                    pm = tg[:(tg.size // plen) * plen].reshape(-1, plen).mean(axis=1)
                    for q, val in enumerate(pm):
                        u[k + q] = val
                continue
            u[k] = segment_target(static, probe[a:b], sr, lut)
        # lock-in gain per segment
        log(f"main trace {name}: lock-in")
        gdb: list[Optional[np.ndarray]] = []
        for k, r in enumerate(rows):
            if r["kind"] in MAIN_NO_GR_KINDS:
                gdb.append(None)
                continue
            f = r["carrier"]
            w = lockin_window(f, sr)
            a0, b0 = max(0, r["a"] - w), min(probe.size, r["b"] + w)
            ai = lockin_amp(probe[a0:b0], a0, f, sr, w)
            ao = lockin_amp(proc[a0:b0], a0, f, sr, w)
            pos = s_t0 + np.arange(int(i0[k]), int(i0[k] + seg_n[k])) * step - a0
            pos = pos[(pos >= 0) & (pos < ai.size)]
            g = 20.0 * np.log10(np.maximum(ao[pos], 1e-12) / np.maximum(ai[pos], 1e-12))
            g[ai[pos] < 1e-7] = np.nan
            if g.size < seg_n[k]:
                g = np.concatenate([g, np.full(int(seg_n[k]) - g.size, np.nan)])
            gdb.append(g)
        rest = [float(np.nanmean(gdb[k][-3000:])) for k, r in enumerate(rows)
                if r["kind"] == "static_step" and r["level"] in (-48.0, -40.0, -32.0) and gdb[k] is not None]
        g0 = {"1000": float(np.median(rest))}
        t4 = next(k for k, r in enumerate(rows) if r["kind"] == "release_tail")
        g0["4000"] = float(np.nanmean(gdb[t4][-1000:])) + float(u[t4])
        gr = np.full(n, np.nan)
        for k, r in enumerate(rows):
            if gdb[k] is None:
                continue
            g = g0["4000"] if abs(r["carrier"] - 4000.0) < 1.0 else g0["1000"]
            gr[i0[k]:i0[k] + seg_n[k]] = g - gdb[k][:int(seg_n[k])]
        if fb:
            log(f"main trace {name}: feedback targets from the recorded output")
            n_samp = int(i0[-1]) * step
            pos_all = s_t0 + np.arange(int(i0[-1])) * step
            gr_fill = np.where(np.isfinite(gr), gr, 0.0)
            gr_audio = np.interp(np.arange(s_t0, s_t0 + n_samp), pos_all, gr_fill)
            for k, r in enumerate(rows):
                if r["kind"] in ("gap", "end"):
                    continue
                a, b = r["a"], r["b"]
                sl = slice(a, min(b, proc.size))
                if r["kind"] == "hyst_sweep":
                    if r["piece"] != 0:
                        continue
                    a0 = int(round(r["sweep_start"] * sr))
                    b0 = min(int(round((r["sweep_start"] + r["sweep_dur"]) * sr)), proc.size)
                    cs = feedback_cell_signal(static, proc[a0:b0], gr_audio[a0 - s_t0:b0 - s_t0])
                    tg = target_series(static, cs, sr, lut, cell=True)
                    plen = int(round(MAIN_PIECE_S * sr))
                    pm = tg[:(tg.size // plen) * plen].reshape(-1, plen).mean(axis=1)
                    for q, val in enumerate(pm):
                        u[k + q] = val
                    continue
                if sl.stop - sl.start < 16:
                    continue
                cs = feedback_cell_signal(static, proc[sl], gr_audio[sl.start - s_t0:sl.stop - s_t0])
                u[k] = segment_target(static, cs, sr, lut, cell=True)
        del cap, probe, proc
        if cache is not None:
            np.savez_compressed(cache, gr=gr, u=u, sig=sig, g0_1k=g0["1000"], g0_4k=g0["4000"])
    unit = cell_gr_unit(static)
    if unit != 1.0:
        gr = np.asarray(gr, dtype=np.float64) / unit        # the cache keeps the measured gain change
    mt = MainTrace(
        name=name, t0_s=t0, sr=sr, gr=gr, seg_i0=i0[:-1], seg_n=seg_n.astype(np.int64), seg_u=np.asarray(u),
        seg_kind=[r["kind"] for r in rows], seg_group=[r["group"] for r in rows],
        seg_carrier=np.array([r["carrier"] for r in rows]), seg_level=np.array([r["level"] for r in rows]),
        seg_id=[r["id"] for r in rows], seg_start_s=np.array([r["start"] for r in rows]),
        seg_dur_s=np.array([r["dur"] for r in rows]), g0=g0, analysis=analysis, manifest=manifest,
        gr_unit=unit)
    _main_masks(mt)
    return mt


def _main_masks(mt: MainTrace) -> None:
    n = mt.n
    seg_of = np.zeros(n, dtype=np.int32)
    last = np.zeros(n, dtype=np.int64)
    near = np.zeros(n, dtype=bool)
    ex = max(1, int(round(MAIN_EXCLUDE_S / DT)))
    for k, (a, m) in enumerate(zip(mt.seg_i0, mt.seg_n)):
        seg_of[a:a + m] = k
        last[a] = a
        near[max(0, a - ex):a + ex] = True
    mt.seg_of = seg_of
    mt.since_s = (np.arange(n) - np.maximum.accumulate(last)) * DT
    groups = np.array(mt.seg_group)[seg_of]
    ok = np.isfinite(mt.gr) & ~near & np.isin(groups, MAIN_TRAIN_GROUPS)
    mt.train_idx = np.flatnonzero(ok)


class MainData:
    """Main-probe trace prepared for the objective: simulation structure, weighted-MSE samples
    and the plateau / burst-end points (one measured mean per point)."""

    def __init__(self, mt: MainTrace, tol: float = SEARCH_TOL_DB):
        self.mt = mt
        self.gr = mt.gr
        self.sim = Sim(None, None, 0.0, tol, i0=mt.seg_i0, cnt=mt.seg_n, u=mt.seg_u, n=mt.n)
        self.idx = mt.train_idx
        self.w = 1.0 / (mt.since_s[self.idx] + WEIGHT_T0_S)
        self.wsum = float(self.w.sum())
        pa, pb, pv, pk = [], [], [], []
        for k, (g, a, m) in enumerate(zip(mt.seg_group, mt.seg_i0, mt.seg_n)):
            e = int(a + m)
            if g in ("static", "knee", "dist"):
                lo, hi = int(a + (1.0 - MAIN_PLATEAU_FRAC) * m), e
            elif g in ("attack", "rel_burst"):
                lo, hi = e - MAIN_BURST_END_MS[0], e - MAIN_BURST_END_MS[1]
            else:
                continue
            val = np.nanmean(mt.gr[lo:hi]) if np.isfinite(mt.gr[lo:hi]).any() else np.nan
            if np.isfinite(val):
                pa.append(lo)
                pb.append(hi)
                pv.append(float(val))
                pk.append(k)
        self.pa, self.pb = np.array(pa, dtype=np.int64), np.array(pb, dtype=np.int64)
        self.pval = np.array(pv)
        self.pk = pk


def _rise(gr: np.ndarray) -> dict[str, float]:
    """10-90 % rise time (ms on the 1 ms grid) and final GR of a burst response."""
    g = np.maximum(np.nan_to_num(gr, nan=0.0), 0.0)
    if g.size < 3 or g.max() < 0.2:
        return {"t10_90_ms": 0.0, "peak_db": float(g.max()) if g.size else 0.0, "end_db": 0.0}
    pk = float(g.max())
    i10 = int(np.argmax(g >= 0.1 * pk))
    i90 = int(np.argmax(g >= 0.9 * pk))
    return {"t10_90_ms": float(max(i90 - i10, 0)) * 1000.0 * DT, "peak_db": pk,
            "end_db": float(np.mean(g[max(0, g.size - 3):max(1, g.size - 1)]))}


def evaluate_main(pred: np.ndarray, md: MainData) -> dict[str, Any]:
    """Errors of a main-trace prediction: RMSE over the trained samples (per group), plateau
    and burst-end points per group, diagnostics on the groups outside the objective
    (sidechain tones, hyst sweeps, reference tone), attack-burst rise times."""
    mt = md.mt
    groups = np.array(mt.seg_group)[mt.seg_of]
    out: dict[str, Any] = {"train_rmse_db": _rmse(pred, mt, mt.train_idx), "group_rmse_db": {},
                           "plateau": [], "diagnostic": {}}
    for g in MAIN_TRAIN_GROUPS:
        ix = mt.train_idx[groups[mt.train_idx] == g]
        r = _rmse(pred, mt, ix)
        if r is not None:
            out["group_rmse_db"][g] = r
    cs = np.concatenate(([0.0], np.cumsum(pred)))
    pe = (cs[md.pb] - cs[md.pa]) / (md.pb - md.pa) - md.pval
    out["plateau_rmse_db"] = float(math.sqrt(float(np.mean(pe * pe)))) if pe.size else None
    per: dict[str, list[float]] = {}
    for e, k in zip(pe, md.pk):
        per.setdefault(mt.seg_group[k], []).append(float(e))
        out["plateau"].append({"id": mt.seg_id[k], "group": mt.seg_group[k], "level_db": float(mt.seg_level[k]),
                               "direction": None, "pred_minus_meas_db": float(e)})
    out["plateau_group_rmse_db"] = {g: float(math.sqrt(np.mean(np.square(v)))) for g, v in per.items()}
    for g in ("sc", "hyst", "ref"):
        ix = np.flatnonzero(np.isfinite(mt.gr) & (groups == g))
        ix = ix[mt.since_s[ix] >= MAIN_EXCLUDE_S]
        r = _rmse(pred, mt, ix)
        if r is not None:
            out["diagnostic"][g] = r
    out["sc_end"] = []
    for k, g in enumerate(mt.seg_group):
        if g == "sc":
            a, m = int(mt.seg_i0[k]), int(mt.seg_n[k])
            lo = int(a + 0.65 * m)
            out["sc_end"].append({"freq_hz": float(mt.seg_carrier[k]), "meas": float(np.nanmean(mt.gr[lo:a + m])),
                                  "pred": float(np.mean(pred[lo:a + m]))})
    att = {r.get("duration_ms"): r for r in mt.analysis.get("attack", {}).get("tests", [])}
    rows = []
    for k, g in enumerate(mt.seg_group):
        if g != "attack":
            continue
        a, m = int(mt.seg_i0[k]), int(mt.seg_n[k])
        meas = _rise(mt.gr[a:a + m])
        prd = _rise(pred[a:a + m])
        ar = att.get(int(round(mt.seg_dur_s[k] * 1000.0)), {})
        rows.append({"burst_ms": int(round(mt.seg_dur_s[k] * 1000.0)), "meas": meas, "pred": prd,
                     "analysis_attack_ms": ar.get("attack_ms"), "analysis_final_gr_db": ar.get("final_gr_db")})
    out["attack_bursts"] = rows
    return out


def main_levels(p: CompressorParams, mt: MainTrace, rows: list[int]) -> tuple[list[float], float]:
    """Input level per 1 ms step (peak domain, dB, silence for gaps) of the given main-trace rows
    for ``simulate_dynamics``: each carrier's sidechain gain and detector reading is folded in as
    (offset at the carrier - offset at 1 kHz); the returned reference offset is the 1 kHz one."""
    off_ref = sine_detector_offset_db(p, mt.sr, 1000.0)
    cache: dict[float, float] = {}
    out: list[float] = []
    for k in rows:
        n = int(mt.seg_n[k])
        if mt.seg_group[k] == "gap":
            out += [SILENCE_DB] * n
            continue
        f = float(mt.seg_carrier[k])
        if f not in cache:
            cache[f] = sine_detector_offset_db(p, mt.sr, f) - off_ref
        out += [float(mt.seg_level[k]) + SINE_CREST_DB + cache[f]] * n
    return out, off_ref


def main_blocks(mt: MainTrace) -> list[tuple[int, int]]:
    """Row ranges (first, last) of the main trace with steady sine content, each started from
    rest in the agreement check: reference tone + static + knee steps; attack and release
    bursts, tails and tones; distortion steps (the crest waveforms and hyst sweeps are not
    sine segments)."""
    groups = mt.seg_group
    sine = [g not in ("crest", "hyst") for g in groups]
    blocks, first = [], None
    for k, ok in enumerate(sine + [False]):
        if ok and first is None:
            first = k
        elif not ok and first is not None:
            blocks.append((first, k - 1))
            first = None
    return blocks


def main_control_rate_rms(p: CompressorParams, mt: MainTrace, audio: np.ndarray, sr: int,
                          blocks: Optional[list[tuple[int, int]]] = None) -> dict[str, Any]:
    """RMS GR difference (dB) between UniversalCompressor at the probe's rate and the 1 ms
    control-rate models over the main-trace blocks (each started from rest): (a)
    ``simulate_dynamics`` with the per-carrier detector offsets (the generic loop, detector
    included) and (b) the per-segment closed form with the audio-derived targets (no detector
    release: not exact within ~15 ms after a downward level step). 3 ms around segment starts
    are excluded."""
    step = int(round(sr * DT))
    ex = max(1, int(round(MAIN_EXCLUDE_S / DT)))
    v = variant_from_params(p)
    d = params_dict(p)
    e_gen: list[np.ndarray] = []
    e_cf: list[np.ndarray] = []
    for first, last in (blocks if blocks is not None else main_blocks(mt)):
        a = int(round(mt.seg_start_s[first] * sr))
        b = int(round((mt.seg_start_s[last] + mt.seg_dur_s[last]) * sr))
        _, gr = UniversalCompressor(p, sr, 1).process(audio[a:b, :1], record_gr=True)
        ga = gr[::step, 0]
        rows = list(range(first, last + 1))
        lv, off = main_levels(p, mt, rows)
        gen = simulate_dynamics(lv, p, GRID_HZ, level_offset_db=off)
        i0 = mt.seg_i0[rows] - mt.seg_i0[first]
        cnt = mt.seg_n[rows]
        sim = Sim(None, None, 0.0, 1e-12, i0=i0, cnt=cnt, u=mt.seg_u[rows], n=int(i0[-1] + cnt[-1]))
        cf = predict(v, sim, d)
        m = min(ga.size, gen.size)
        mask = np.ones(m, dtype=bool)
        for a0 in i0:
            mask[max(0, a0 - ex):a0 + ex] = False
        e_gen.append((gen[:m] - ga[:m])[mask])
        e_cf.append((cf[:m] - ga[:m])[mask])
    eg, ec = np.concatenate(e_gen), np.concatenate(e_cf)
    return {"rms_db": float(math.sqrt(float(np.mean(eg * eg)))), "max_db": float(np.max(np.abs(eg))),
            "closed_form_rms_db": float(math.sqrt(float(np.mean(ec * ec)))),
            "closed_form_max_db": float(np.max(np.abs(ec))), "samples": int(eg.size)}


def main_control_rate_agreement(p: CompressorParams, mt: MainTrace, probe_wav: str | Path) -> dict[str, Any]:
    """``main_control_rate_rms`` on the probe wav of a session."""
    audio, sr = read_wav(probe_wav)
    return main_control_rate_rms(p, mt, audio, sr)


def variant_from_params(p: CompressorParams) -> Variant:
    """The Variant (structure flags) that describes an opto CompressorParams."""
    k = len(p.opto_weights)
    return make_variant("opto_max" if p.opto_combine == "max" else "opto", k, p.opto_dose_k > 0.0, p.opto_level_k > 0.0, p.opto_hist_k > 0.0,
                        p.opto_creep > 0.0, bool(p.opto_hist_mid) and p.opto_hist_k > 0.0,
                        p.opto_lin_db_s > 0.0)


def params_dict(p: CompressorParams) -> dict[str, float]:
    """Fitter parameter dict (natural units) of an opto CompressorParams (inverse of to_params)."""
    w = list(p.opto_weights)
    k = len(w)
    d: dict[str, float] = {"attack_ms": float(p.attack_ms), "tau_r1_ms": float(p.opto_release_ms[0])}
    if p.opto_combine == "max":
        d.update({"w1": w[0], "w2": w[1], "tau_c2_ms": float(p.opto_charge_ms[1]),
                  "tau_r2_ms": float(p.opto_release_ms[1])})
    elif k == 2:
        d.update({"w2": w[1], "tau_c2_ms": float(p.opto_charge_ms[1]), "tau_r2_ms": float(p.opto_release_ms[1])})
    else:
        d.update({"f2": w[1] / max(1.0 - w[2], 1e-12), "tau_c2_ms": float(p.opto_charge_ms[1]),
                  "tau_r2_ms": float(p.opto_release_ms[1]), "f3": w[2],
                  "tau_c3_ms": float(p.opto_charge_ms[2]), "tau_r3_ms": float(p.opto_release_ms[2])})
    if p.opto_dose_k > 0.0:
        d["k_dose"] = float(p.opto_dose_k)
    if p.opto_level_k > 0.0:
        d["k_lvl"] = float(p.opto_level_k)
    if p.opto_hist_k > 0.0:
        d["k_hist"] = float(p.opto_hist_k)
    if p.opto_creep > 0.0:
        d["c_creep"] = float(p.opto_creep)
    if p.opto_lin_db_s > 0.0:
        d["r_lin_db_s"] = float(p.opto_lin_db_s)
    return d


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

VARIANTS = [("opto", 2, False), ("opto", 2, True), ("opto", 3, False), ("opto", 3, True)]
MEMORYLESS = [("single", 1, False), ("combined", 1, False), ("dual", 1, False)]


def _static_for(model_path: str | Path) -> CompressorParams:
    return load_params(model_path)


def _fit_one(tr: Trace, static: CompressorParams, objective: str, oi: int, kind: str, k: int,
             dose: bool, seed: int, quick: bool) -> dict[str, Any]:
    """Fit one variant under one objective (top level so a process pool can run it)."""
    off = sine_detector_offset_db(static, int(tr.manifest["sample_rate"]))
    sim = Sim(tr, static, off)
    prob = Problem([tr], [sim], weighting=objective)
    v = make_variant(kind, k, dose)
    rng = np.random.default_rng([seed, zlib.crc32(v.name.encode()), oi])
    t0 = time.time()
    kw = dict(n_rand=400, n_starts=3, nm_iter=200) if quick else dict(n_rand=1500, n_starts=6, nm_iter=500)
    x, f, ne = optimise(v, prob, rng, log=None, **kw)
    res = evaluate(v, x, tr, sim)
    res["bic_plain_mse"] = res["bic"]
    res.update(info_criteria(f * f, int(tr.train_idx.size), v.n_params))   # IC of the fitted objective
    res.update({"name": v.name, "kind": kind, "k": k, "dose": dose, "objective_value": f,
                "theta": x.tolist(), "seconds": time.time() - t0, "evals": ne})
    return res


def _pmap(workers: int, jobs: list[tuple[Callable[..., Any], tuple]]) -> list[Any]:
    """Run fn(*args) jobs, in a process pool when workers > 1 (results in job order)."""
    if workers <= 1 or len(jobs) <= 1:
        return [fn(*args) for fn, args in jobs]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
        futs = [ex.submit(fn, *args) for fn, args in jobs]
        return [f.result() for f in futs]


def resolve_engine(engine: str = "auto") -> str:
    """"numpy" | "torch"; "auto" = torch when CUDA is available, else numpy."""
    if engine == "auto":
        try:
            import torch
            return "torch" if torch.cuda.is_available() else "numpy"
        except ImportError:
            return "numpy"
    if engine not in ("numpy", "torch"):
        raise ValueError(f"engine must be numpy, torch or auto, not {engine!r}")
    return engine


def fit_session(tr: Trace, static: CompressorParams, seed: int = 20261128, quick: bool = False,
                log: Callable[[str], None] = lambda s: None, workers: int = 1, engine: str = "numpy",
                device: str = "auto", budget_s: Optional[float] = None) -> dict[str, Any]:
    """Fit all variants to one trace under both objectives (OBJECTIVES)."""
    if engine == "torch":
        from . import opto_torch
        return opto_torch.fit_session(tr, static, seed=seed, quick=quick, log=log, device=device,
                                      budget_s=budget_s)
    off = sine_detector_offset_db(static, int(tr.manifest["sample_rate"]))
    out: dict[str, Any] = {"detector_offset_db": off, "objectives": {o: {} for o in OBJECTIVES}}
    jobs = []
    keys = []
    for oi, objective in enumerate(OBJECTIVES):
        for kind, k, dose in MEMORYLESS + VARIANTS:
            jobs.append((_fit_one, (tr, static, objective, oi, kind, k, dose, seed, quick)))
            keys.append(objective)
    for objective, res in zip(keys, _pmap(workers, jobs)):
        out["objectives"][objective][res["name"]] = res
        log(f"  [{objective}] {res['name']}: train {res['train_rmse_db']:.3f} dB, hold-out "
            f"{res['holdout_rmse_db']:.3f} dB, t90 |ln| {_f(res['t90_error']['mean_abs_ln'], 2)}, "
            f"{res['evals']} evals, {res['seconds']:.0f} s")
    return out


def recommend(variants: dict[str, Any], margin: float = 10.0) -> str:
    """Lowest BIC; among variants within ``margin`` BIC of it, the one with fewest parameters
    (ties: lowest BIC). Memoryless forms compete too. BIC uses the mean square of the objective
    each variant was fitted with."""
    best = min(v["bic"] for v in variants.values())
    near = [(v["n_params"], v["bic"], n) for n, v in variants.items() if v["bic"] <= best + margin]
    near.sort()
    return near[0][2]


def predict_other(tr: Trace, static: CompressorParams, v: Variant, theta: np.ndarray) -> dict[str, Any]:
    """Apply release parameters fitted elsewhere to another session (its own static curve)."""
    off = sine_detector_offset_db(static, int(tr.manifest["sample_rate"]))
    sim = Sim(tr, static, off)
    d = unpack(v, np.asarray(theta))
    pred = predict(v, sim, d)
    zero = np.zeros_like(pred)
    base = _rmse(zero, tr, tr.train_idx)
    return {
        "train_rmse_db": _rmse(pred, tr, tr.train_idx), "holdout_rmse_db": _rmse(pred, tr, tr.holdout_idx),
        "zero_gr_rmse_db": base, "group_rmse_db": group_rmse(pred, tr),
        "t90_error": t90_log_error(pred, tr), "tables": cell_tables(pred, tr),
    }


def fit_joint(traces: list[Trace], statics: list[CompressorParams], v: Variant, seed: int = 20261128,
              quick: bool = False, objective: str = "logtime_t90",
              log: Callable[[str], None] = lambda s: None, engine: str = "numpy", device: str = "auto",
              budget_s: Optional[float] = None) -> dict[str, Any]:
    """Shared release parameters over several sessions, each with its own static curve."""
    if engine == "torch":
        from . import opto_torch
        return opto_torch.fit_joint(traces, statics, v, seed=seed, quick=quick, objective=objective, log=log,
                                    device=device, budget_s=budget_s)
    sims = [Sim(t, s, sine_detector_offset_db(s, int(t.manifest["sample_rate"])))
            for t, s in zip(traces, statics)]
    prob = Problem(traces, sims, weighting=objective)
    rng = np.random.default_rng([seed, 7])
    kw = dict(n_rand=400, n_starts=3, nm_iter=200) if quick else dict(n_rand=1500, n_starts=6, nm_iter=500)
    x, f, ne = optimise(v, prob, rng, log=log, **kw)
    d = unpack(v, x)
    per = []
    for t, sim in zip(traces, sims):
        pred = predict(v, sim, d)
        per.append({"name": t.name, "train_rmse_db": _rmse(pred, t, t.train_idx),
                    "holdout_rmse_db": _rmse(pred, t, t.holdout_idx),
                    "t90_error": t90_log_error(pred, t),
                    "group_rmse_db": group_rmse(pred, t), "tables": cell_tables(pred, t)})
    return {"variant": v.name, "objective": objective, "params": d, "theta": x.tolist(),
            "objective_value": f, "flags": bound_flags(v, x), "sessions": per, "evals": ne}


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def _f(v: Any, nd: int = 2) -> str:
    return "-" if v is None else f"{v:.{nd}f}"


def _jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    return o


def _ptxt(d: dict[str, float]) -> str:
    return ", ".join(f"{k} {val:.4g}" for k, val in d.items())


OBJECTIVE_TEXT = {
    "rmse": "plain GR RMSE (brief)",
    "logtime_t90": "log-time weighted GR MSE + t90 log-ratio term",
}


def _probe_rows(rows: list[dict[str, Any]]) -> list[str]:
    L = ["| burst ms | GR end meas | GR end pred | dominant tau meas ms | dominant tau pred ms | pred taus ms |",
         "|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['burst_ms']} | {_f(r['gr_end_meas_db'], 2)} | {_f(r['gr_end_pred_db'], 2)} | "
                 f"{_f(r['dominant_tau_meas_ms'], 0)} | {_f(r['dominant_tau_pred_ms'], 0)} | "
                 f"{', '.join(f'{t:.0f}' for t in r['taus_pred_ms'])} |")
    return L


def format_report(rep: dict[str, Any]) -> str:
    L: list[str] = ["# Opto model fit", ""]
    p2 = rep["primary"]
    ag = rep.get("agreement") or {}
    L.append(f"Primary session: `{rep['primary_name']}`. Trace: {rep['trace']['n_seconds']:.0f} s at 1 ms, "
             f"{rep['trace']['n_train']} training samples (random segment + its tail held out: "
             f"{rep['trace']['n_holdout']} samples). Excluded from the objective: 5 ms around level "
             f"transitions, the level reference and the initial rest (g0 is taken from it). The static "
             f"target uses the session's main model; the detector's reading of a sine "
             f"({p2['detector_offset_db']:.3f} dB) is added to the level, as the audio-rate engine does.")
    if ag:
        L.append("")
        L.append(f"Control-rate simulation vs UniversalCompressor at 48 kHz on the whole probe (recommended "
                 f"model): {_f(ag.get('rms_db'), 4)} dB RMS, max {_f(ag.get('max_db'), 3)} dB over "
                 f"{ag.get('samples')} samples.")
    L += ["", "Two objectives were fitted for every variant:", ""]
    for o in OBJECTIVES:
        L.append(f"- `{o}`: {OBJECTIVE_TEXT[o]}")
    L += ["", "BIC = n_eff ln(MSE_obj) + k ln(n_eff), MSE_obj the mean square of the objective the variant was "
          "fitted with (the plain training MSE for `rmse`), n_eff = training samples x 1 ms / "
          f"{DECORRELATION_S * 1000:.0f} ms (one effective sample per 50 ms: the fastest release components "
          "are 5-50 ms and the 1 ms samples within that span are strongly correlated). Recommendation rule "
          "(within the log-time/t90 objective): lowest BIC, then the fewest parameters among variants "
          "within 10 BIC. 't90 |ln|' is the mean/max absolute ln(predicted/measured t90) over the 8 matrix "
          "and gap cells.", ""]
    for o in OBJECTIVES:
        vs = p2["objectives"][o]
        best = min(v["bic"] for v in vs.values())
        L += [f"## Variants, objective `{o}`", "",
              "| variant | params | train RMSE dB | held-out RMSE dB | log-time RMSE dB | t90 mean/max abs ln | BIC | dBIC | flags |",
              "|---|---|---|---|---|---|---|---|---|"]
        for n, v in vs.items():
            te = v["t90_error"]
            L.append(f"| {n} | {v['n_params']} | {v['train_rmse_db']:.3f} | {_f(v['holdout_rmse_db'], 3)} | "
                     f"{v['train_logtime_rmse_db']:.3f} | {_f(te['mean_abs_ln'], 2)} / {_f(te['max_abs_ln'], 2)} | "
                     f"{v['bic']:.0f} | {v['bic'] - best:.0f} | {'; '.join(v['flags']) or '-'} |")
        L.append("")
        for n, v in vs.items():
            L.append(f"- {n}: {_ptxt(v['params'])}")
        L.append("")
    L += [f"**Recommended: {rep['recommended']} (objective `{rep['recommended_objective']}`).** "
          f"Best variant under the plain-RMSE objective: {rep['recommended_rmse']}.", ""]
    names = list(p2["objectives"][rep["recommended_objective"]])

    def table(obj: str, title: str, key: str, group: str) -> None:
        vs = p2["objectives"][obj]
        L.extend([title, ""])
        rows0 = [r for r in vs[names[0]]["tables"]["cells"] if r["group"] == group]
        L.append(f"| cell | level dBFS | end GR meas | {key} meas | " + " | ".join(names) + " |")
        L.append("|---|---|---|---|" + "---|" * len(names))
        for i, r in enumerate(rows0):
            preds = []
            for n in names:
                rr = [x for x in vs[n]["tables"]["cells"] if x["group"] == group][i]
                preds.append(f"{_f(rr[key + '_pred'], 0)} (GR {_f(rr['end_gr_pred'], 1)})")
            L.append(f"| {r['cell']} | {r['level_db']:g} | {_f(r['end_gr_meas'], 2)} | "
                     f"{_f(r[key + '_meas'], 0)} | " + " | ".join(preds) + " |")
        L.append("")

    for o in OBJECTIVES:
        table(o, f"## t90 (ms) after the burst, matrix cells, objective `{o}` (predicted, with predicted end GR)",
              "t90", "matrix")
        table(o, f"## Gap test t90 (ms), objective `{o}`: -24 dBFS 0.2 s probe after a 5 s hard burst "
                 f"(rested: 187 ms)", "t90", "gap")
    table(rep["recommended_objective"], "## t50 (ms), matrix cells, recommended objective", "t50", "matrix")
    for o in OBJECTIVES:
        vs = p2["objectives"][o]
        L += [f"## RMSE per segment group (dB), objective `{o}`", "",
              "| variant | matrix | gap | train | step | random (held out) |", "|---|---|---|---|---|---|"]
        for n, v in vs.items():
            g = v["group_rmse_db"]
            L.append(f"| {n} | " + " | ".join(_f(g.get(k), 3) for k in ["matrix", "gap", "train", "step", "random"]) + " |")
        first = next(iter(vs.values()))["tables"]["trains"]
        L += ["", f"Burst train build-up (8 x 200 ms, end GR last - first, dB), objective `{o}`: measured "
              + ", ".join(f"{_f(t['buildup_meas'], 2)} (analysis {_f(t['buildup_meas_analysis'], 2)})" for t in first)
              + "; predicted: "
              + "; ".join(f"{n} " + ", ".join(_f(t['buildup_pred'], 2) for t in v['tables']['trains'])
                          for n, v in vs.items()), ""]
    if rep.get("cross"):
        L += ["## Cross-session check", ""]
        for c in rep["cross"]:
            dy = c["dynamics"]
            L.append(f"### {c['name']}: its own static curve + release parameters fitted on "
                     f"`{rep['primary_name']}` ({rep['recommended']})")
            L.append("")
            L.append(f"- dynamics trace GR RMSE: train {_f(dy['train_rmse_db'], 3)} dB, held-out "
                     f"{_f(dy['holdout_rmse_db'], 3)} dB (zero-GR reference: {_f(dy['zero_gr_rmse_db'], 3)} dB)")
            L.append("- group RMSE: " + ", ".join(f"{k} {v:.3f}" for k, v in dy["group_rmse_db"].items()))
            cells = [r for r in dy["tables"]["cells"]
                     if r["t90_meas"] is not None and (r["end_gr_meas"] or 0.0) >= T90_MIN_GR_DB]
            if cells:
                L.append("- t90 predicted vs measured: " + "; ".join(
                    f"{r['cell']} {_f(r['t90_pred'], 0)} vs {_f(r['t90_meas'], 0)} ms (GR end "
                    f"{_f(r['end_gr_pred'], 2)} vs {_f(r['end_gr_meas'], 2)})" for r in cells))
            for t in dy["tables"]["trains"]:
                L.append(f"- train build-up: predicted {_f(t['buildup_pred'], 2)} dB, measured "
                         f"{_f(t['buildup_meas'], 2)} dB")
            L += ["", "Main-probe release bursts (dominant tau as the analysis measures it, on the model's GR):", ""]
            L += _probe_rows(c.get("main_probe_release", []))
            if c.get("main_probe_validation"):
                mv = c["main_probe_validation"]
                L += ["", f"Main-probe validation with this model: corr {_f(mv['corr'], 3)}, GR RMSE "
                      f"{_f(mv['gr_rmse_db'], 2)} dB, attack {_f(mv['attack_rmse_db'], 2)}, "
                      f"release {_f(mv['release_rmse_db'], 2)}."]
            L.append("")
    if rep.get("primary_main_probe_release"):
        L += [f"## {rep['primary_name']} main-probe release bursts, predicted by its own fit", ""]
        L += _probe_rows(rep["primary_main_probe_release"])
        L.append("")
    if rep.get("joint"):
        j = rep["joint"]
        L += ["## Joint refit (shared release parameters, per-session static curve)", "",
              f"Variant {j['variant']}, objective `{j['objective']}`: {_ptxt(j['params'])}",
              "", f"Flags: {'; '.join(j['flags']) or '-'}", "",
              "| session | train RMSE dB | held-out RMSE dB | t90 mean abs ln | matrix | gap | train | step |",
              "|---|---|---|---|---|---|---|---|"]
        for sx in j["sessions"]:
            g = sx["group_rmse_db"]
            L.append(f"| {sx['name']} | {_f(sx['train_rmse_db'], 3)} | {_f(sx['holdout_rmse_db'], 3)} | "
                     f"{_f(sx['t90_error']['mean_abs_ln'], 2)} | "
                     + " | ".join(_f(g.get(k), 3) for k in ["matrix", "gap", "train", "step"]) + " |")
        for name, mv in (j.get("main_probe_validation") or {}).items():
            L += ["", f"{name} main-probe validation, joint model: corr {_f(mv['corr'], 3)}, GR RMSE "
                      f"{_f(mv['gr_rmse_db'], 2)} dB, attack {_f(mv['attack_rmse_db'], 2)}, "
                      f"release {_f(mv['release_rmse_db'], 2)}."]
        for name, rows in (j.get("main_probe_release") or {}).items():
            L += ["", f"{name} main-probe release bursts, joint model:", ""] + _probe_rows(rows)
        L.append("")
    if rep.get("validation"):
        L += ["## Main-probe validation (primary session, full probe)", "",
              "| model | corr | GR RMSE dB | attack RMSE dB | release RMSE dB |", "|---|---|---|---|---|"]
        for n, mv in rep["validation"].items():
            L.append(f"| {n} | {_f(mv['corr'], 3)} | {_f(mv['gr_rmse_db'], 2)} | {_f(mv['attack_rmse_db'], 2)} | "
                     f"{_f(mv['release_rmse_db'], 2)} |")
        L.append("")
    return "\n".join(L) + "\n"


def write_outputs(rep: dict[str, Any], out_dir: str | Path, model: CompressorParams,
                  model_name: str = "la2a") -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    mp = out / f"model_{model_name}_opto.json"
    mp.write_text(json.dumps(model.to_dict(), indent=2), encoding="utf-8")
    paths.append(mp)
    jp = out / "opto_fit.json"
    jp.write_text(json.dumps(_jsonable(rep), indent=1), encoding="utf-8")
    paths.append(jp)
    rp = out / "opto_fit.md"
    rp.write_text(format_report(rep), encoding="utf-8")
    paths.append(rp)
    return paths


def run_fit_opto(session_dir: str | Path, out_dir: Optional[str | Path] = None,
                 cross_sessions: Optional[list[str | Path]] = None, scratch: Optional[str | Path] = None,
                 validate: bool = True, quick: bool = False, seed: int = 20261128,
                 workers: int = 1, model_name: str = "la2a",
                 log: Callable[[str], None] = print, engine: str = "numpy", device: str = "auto",
                 budget_s: Optional[float] = None) -> dict[str, Any]:
    """Whole analysis: fit variants on session_dir, cross-session check, joint refit, validation.

    workers > 1 runs the variant fits and the (slow, audio-rate) checks in a process pool.
    ``engine`` "torch": the variant fits and the joint refit run on the GPU (``opto_torch``), one
    after the other in this process (``workers`` then only applies to the audio-rate checks).
    """
    sdir = Path(session_dir)
    out_dir = Path(out_dir) if out_dir else sdir
    scratch = Path(scratch) if scratch else None
    cross_sessions = [Path(c) for c in (cross_sessions or [])]
    static = _static_for(sdir / "01_main" / "analysis" / "model.json")
    log(f"building trace {sdir.name}")
    tr = to_cell_units(build_trace(sdir, sdir.name, scratch), static)
    rep: dict[str, Any] = {
        "primary_name": sdir.name, "seed": seed,
        "trace": {"n_seconds": tr.n * DT, "n_train": int(tr.train_idx.size),
                  "n_holdout": int(tr.holdout_idx.size)},
    }
    log("fitting variants")
    prim = fit_session(tr, static, seed=seed, quick=quick, log=log, workers=workers, engine=engine,
                       device=device, budget_s=budget_s)
    rep["primary"] = prim
    obj = "logtime_t90"
    rep["recommended_objective"] = obj
    rec = recommend(prim["objectives"][obj])
    rep["recommended"] = rec
    rep["recommended_rmse"] = recommend(prim["objectives"]["rmse"])
    rv = prim["objectives"][obj][rec]
    var = make_variant(rv["kind"], rv["k"], rv["dose"])
    d = rv["params"]
    model = to_params(var, d, static)
    model.name = f"{model_name}_opto"
    log(f"recommended: {rec} ({obj})")

    traces = [tr]
    statics = [static]
    dirs = [sdir]
    rep["cross"] = []
    for cdir in cross_sessions:
        cstatic = _static_for(cdir / "01_main" / "analysis" / "model.json")
        ctr = to_cell_units(build_trace(cdir, cdir.name, scratch), cstatic)
        log(f"cross-session prediction on {cdir.name}")
        rep["cross"].append({"name": cdir.name,
                             "dynamics": predict_other(ctr, cstatic, var, np.asarray(rv["theta"]))})
        traces.append(ctr)
        statics.append(cstatic)
        dirs.append(cdir)

    # Stage A: everything that needs only the primary fit (and the joint fit, in parallel).
    jobs: list[tuple[Callable[..., Any], tuple]] = []
    tags: list[tuple] = []
    jr_torch = None
    if len(traces) > 1:
        if engine == "torch":      # GPU: in this process, not in the worker pool
            jr_torch = fit_joint(traces, statics, var, seed, quick, obj, log, "torch", device, budget_s)
        else:
            jobs.append((fit_joint, (traces, statics, var, seed, quick, obj)))
            tags.append(("joint",))
    if validate:
        jobs += [(control_rate_agreement, (model, tr, sdir / "02_dynamics" / "probe.wav")),
                 (main_probe_release_taus, (model, sdir)),
                 (main_probe_validation, (static, sdir)),
                 (main_probe_validation, (model, sdir))]
        tags += [("agreement",), ("primary_taus",), ("val_original",), ("val_opto",)]
        for i, (cst, cd) in enumerate(zip(statics[1:], dirs[1:])):
            cm = to_params(var, d, cst)
            jobs += [(main_probe_release_taus, (cm, cd)), (main_probe_validation, (cm, cd))]
            tags += [("cross_taus", i), ("cross_val", i)]
    log(f"stage A: {len(jobs)} jobs")
    res = dict(zip(tags, _pmap(workers, jobs)))
    jr = jr_torch if engine == "torch" and len(traces) > 1 else res.get(("joint",))
    if validate:
        rep["agreement"] = res[("agreement",)]
        rep["primary_main_probe_release"] = res[("primary_taus",)]
        rep["validation"] = {"original (dual, memoryless)": res[("val_original",)],
                             f"opto ({rec})": res[("val_opto",)]}
        for i, entry in enumerate(rep["cross"]):
            entry["main_probe_release"] = res[("cross_taus", i)]
            entry["main_probe_validation"] = res[("cross_val", i)]
    if jr is not None:
        if validate:
            jobs2: list[tuple[Callable[..., Any], tuple]] = []
            for t, st, dirp in zip(traces, statics, dirs):
                jm = to_params(var, jr["params"], st)
                jobs2 += [(main_probe_validation, (jm, dirp)), (main_probe_release_taus, (jm, dirp))]
            log(f"stage B: {len(jobs2)} jobs")
            out2 = _pmap(workers, jobs2)
            jr["main_probe_validation"] = {t.name: out2[2 * i] for i, t in enumerate(traces)}
            jr["main_probe_release"] = {t.name: out2[2 * i + 1] for i, t in enumerate(traces)}
        rep["joint"] = jr
    write_outputs(rep, out_dir, model, model_name)
    return rep


# ---------------------------------------------------------------------------
# v2: joint fit on the dynamics probe and the main-probe segments, attack refinements
# ---------------------------------------------------------------------------

V2_VARIANTS: list[tuple[str, dict[str, bool]]] = [
    ("base", dict(dose=True)),
    ("lvl", dict(dose=True, lvl=True)),
    ("hist", dict(dose=True, hist=True)),
    ("lvl+hist", dict(dose=True, lvl=True, hist=True)),
    ("creep", dict(dose=True, creep=True)),
    ("lvl+hist+creep", dict(dose=True, lvl=True, hist=True, creep=True)),
    ("lvl+hist+histmid", dict(dose=True, lvl=True, hist=True, mid=True)),
]
W_MAIN = 1.0           # weight of the main-probe log-time weighted MSE in the joint objective
W_PT = 1.0             # weight of the plateau / burst-end point MSE (static steps, knee, dist, bursts)
AUDIO_WORKERS = 6      # audio-rate full-probe runs need ~2 GB each
JOINT_BUDGET = dict(n_rand=2500, n_starts=8, nm_iter=700)
JOINT_BUDGET_QUICK = dict(n_rand=300, n_starts=2, nm_iter=150)


def _map_theta(src: Variant, x: np.ndarray, dst: Variant, new_frac: float = 0.0) -> np.ndarray:
    """Log-parameter vector of ``dst`` from ``src``'s: shared names copied, new ones at
    lower bound + new_frac * (hi - lo)."""
    vals = dict(zip(src.names, x))
    out = []
    for n, lo, hi in zip(dst.names, dst.lo, dst.hi):
        out.append(vals[n] if n in vals else lo + new_frac * (hi - lo))
    return np.array(out)


def _flags_subset(a: dict[str, bool], b: dict[str, bool]) -> bool:
    return all(b.get(k, False) for k, val in a.items() if val)


def _joint_context(session_dir: str | Path, scratch: Optional[str | Path], tol: float,
                   log: Callable[[str], None] = lambda s: None) -> dict[str, Any]:
    sdir = Path(session_dir)
    static = _static_for(sdir / "01_main" / "analysis" / "model.json")
    tr = to_cell_units(build_trace(sdir, sdir.name, scratch), static)
    off = sine_detector_offset_db(static, int(tr.manifest["sample_rate"]))
    mt = build_main_trace(sdir, sdir.name, static, scratch, log=log)
    return {"dir": sdir, "static": static, "tr": tr, "sim": Sim(tr, static, off, tol),
            "mt": mt, "md": MainData(mt, tol), "off": off}


def _fit_joint_job(session_dir: str, scratch: str, flags: dict[str, bool], seed: int, quick: bool,
                   starts: list[tuple[dict[str, bool], list[float]]], polish_only: bool = False,
                   t90_mu: float = T90_MU) -> dict[str, Any]:
    """Fit one opto variant on the dynamics trace and the main-probe trace of ``session_dir``
    (top level so a process pool can run it). ``starts`` = (flags, theta) of fits whose
    parameters seed the search (nested simpler variants, v1)."""
    ctx = _joint_context(session_dir, scratch, SEARCH_TOL_DB)
    prob = Problem([ctx["tr"]], [ctx["sim"]], weighting="logtime_t90", mains=[ctx["md"]],
                   w_main=W_MAIN, w_pt=W_PT, t90_mu=t90_mu)
    v = make_variant("opto", 3, **flags)
    rng = np.random.default_rng([seed, zlib.crc32(v.name.encode()), 2])
    extra: list[np.ndarray] = []
    for fl, th in starts:
        sv = make_variant("opto", 3, **fl)
        for frac in (0.0, 0.45):
            extra.append(_map_theta(sv, np.asarray(th), v, frac))
    bud = dict(JOINT_BUDGET_QUICK if quick else JOINT_BUDGET)
    if polish_only:
        bud = dict(n_rand=20, n_starts=0, nm_iter=bud["nm_iter"])
    t0 = time.time()
    x, f, ne = optimise(v, prob, rng, extra_starts=extra, **bud)
    return {"name": v.name, "flags": flags, "theta": x.tolist(), "objective_value": f,
            "seconds": time.time() - t0, "evals": ne, "n_params": v.n_params,
            "bound_flags": bound_flags(v, x)}


def _dual_params_pred(sim: Sim, p: CompressorParams) -> np.ndarray:
    return predict_dual(sim, p.attack_ms, p.release_fast_ms, p.release_slow_ms, p.release_fast_fraction)


def evaluate_joint_variant(v: Variant, x: np.ndarray, c2: dict[str, Any], c1: Optional[dict[str, Any]]
                           ) -> dict[str, Any]:
    """Control-rate metrics of one fitted variant on the primary session (dynamics + main
    probe) and, with the primary session's release parameters, on the cross session."""
    d = unpack(v, x)
    out: dict[str, Any] = {"params": d, "n_params": v.n_params, "flags": bound_flags(v, x)}
    out["dyn"] = evaluate(v, x, c2["tr"], c2["sim"])
    out["main"] = evaluate_main(predict(v, c2["md"].sim, d), c2["md"])
    if c1 is not None:
        pred = predict(v, c1["sim"], d)
        out["dyn_s1"] = {"train_rmse_db": _rmse(pred, c1["tr"], c1["tr"].train_idx),
                         "holdout_rmse_db": _rmse(pred, c1["tr"], c1["tr"].holdout_idx),
                         "t90_error": t90_log_error(pred, c1["tr"]), "tables": cell_tables(pred, c1["tr"])}
        out["main_s1"] = evaluate_main(predict(v, c1["md"].sim, d), c1["md"])
    return out


def rank_variants(rows: dict[str, dict[str, Any]]) -> dict[str, float]:
    """Mean rank (1 = best) over held-out and full-probe errors, lower is better."""
    keys = {
        "heldout_random_rmse": lambda r: r["control"]["dyn"]["holdout_rmse_db"],
        "t90_mean_abs_ln": lambda r: r["control"]["dyn"]["t90_error"]["mean_abs_ln"],
        "s2_val_gr_rmse": lambda r: r["audio"]["s2"]["validation"]["gr_rmse_db"],
        "s2_val_attack": lambda r: r["audio"]["s2"]["validation"]["attack_rmse_db"],
        "s2_val_release": lambda r: r["audio"]["s2"]["validation"]["release_rmse_db"],
        "s1_val_gr_rmse": lambda r: r["audio"]["s1"]["validation"]["gr_rmse_db"],
        "s1_val_attack": lambda r: r["audio"]["s1"]["validation"]["attack_rmse_db"],
        "buildup_err": lambda r: abs(r["control"]["dyn"]["tables"]["trains"][0]["buildup_pred"]
                                     - r["control"]["dyn"]["tables"]["trains"][0]["buildup_meas"]),
    }
    names = list(rows)
    total = {n: 0.0 for n in names}
    if "s1" not in rows[names[0]]["audio"]:
        keys = {k: f for k, f in keys.items() if not k.startswith("s1_")}
    for fn in keys.values():
        vals = {n: fn(rows[n]) for n in names}
        order = sorted(names, key=lambda n: vals[n])
        for rank, n in enumerate(order, 1):
            total[n] += rank
    return {n: total[n] / len(keys) for n in names}


def main_probe_gr_segments(p: CompressorParams, session_dir: str | Path) -> list[dict[str, Any]]:
    """Per-segment steady-GR errors behind the validation 'GR RMSE' (the same measurement as
    ``analysis._validate_model``: RMS ratio over the last 35 % of every static, knee, sidechain-tone
    and distortion step against the model's mean GR over the same window), full probe, audio rate."""
    from .analysis import load_capture, _slice_for
    from .audio import rms_db
    mdir = Path(session_dir) / "01_main"
    cap = load_capture(mdir / "probe.wav", mdir / "recorded.wav", mdir / "probe.json")
    model = UniversalCompressor(p, cap.sample_rate, cap.channels)
    n = min(cap.probe.shape[0], cap.processed.shape[0])
    _, gr = model.process(cap.probe[:n], record_gr=True)
    rows = []
    for s in cap.manifest["segments"]:
        if s["kind"] not in ("static_step", "knee_step", "sc_tone", "dist_step"):
            continue
        sl = _slice_for(s, cap.sample_rate)
        sl = slice(sl.start, min(sl.stop, n))
        k = min(cap.probe[sl, 0].size, cap.processed[sl, 0].size)
        if k < 16:
            continue
        a0 = int(k * 0.65)
        raw = rms_db(cap.probe[sl, 0][a0:k]) - rms_db(cap.processed[sl, 0][a0:k])
        dnm = 1.0 - p.auto_makeup
        ref = (raw + p.makeup_db) / dnm if abs(dnm) > 0.2 else raw + p.makeup_db
        mod = float(np.mean(gr[sl, 0][a0:k]))
        rows.append({"id": s["id"], "kind": s["kind"], "level_db": s.get("level_db"), "freq_hz": s.get("freq_hz"),
                     "direction": s.get("direction"), "duration_s": s["duration"], "ref_gr_db": float(ref),
                     "model_gr_db": mod, "error_db": mod - float(ref)})
    return rows


ELIGIBLE_T90_MEAN_LN = 0.20     # release memory kept: mean |ln(t90 pred / meas)| over the 8 cells
ELIGIBLE_T90_MAX_LN = 0.40      # ... and the worst cell
ELIGIBLE_HOLDOUT_DB = None      # ... and held-out random RMSE no worse than the v1 fit's


def recommend_v2(rows: dict[str, dict[str, Any]], v1name: str) -> tuple[str, list[str], dict[str, float]]:
    """(recommended, eligible, scores). Eligible = keeps the release-memory accuracy of v1:
    t90 mean / max abs ln within ELIGIBLE_*_LN and held-out random RMSE <= the v1 fit's. The
    recommendation is the lowest mean rank (``rank_variants``) among the eligible variants, ties ->
    fewer parameters; without any eligible variant, among all."""
    v1ho = rows[v1name]["control"]["dyn"]["holdout_rmse_db"]
    cand = [n for n in rows if n != v1name]
    elig = []
    for n in cand:
        c = rows[n]["control"]["dyn"]
        te = c["t90_error"]
        if (te["mean_abs_ln"] <= ELIGIBLE_T90_MEAN_LN and te["max_abs_ln"] <= ELIGIBLE_T90_MAX_LN
                and c["holdout_rmse_db"] <= v1ho):
            elig.append(n)
    pool = elig or cand
    scores = rank_variants({n: rows[n] for n in pool})
    best = min(pool, key=lambda n: (scores[n], rows[n]["control"]["n_params"]))
    return best, elig, scores


def _audio_jobs(models: dict[str, dict[str, CompressorParams]], dirs: dict[str, Path]
                ) -> tuple[list[tuple[Callable[..., Any], tuple]], list[tuple[str, str, str]]]:
    jobs, tags = [], []
    for mname, per in models.items():
        for sname, pm in per.items():
            jobs += [(main_probe_validation, (pm, dirs[sname])), (main_probe_release_taus, (pm, dirs[sname]))]
            tags += [(mname, sname, "validation"), (mname, sname, "release")]
    return jobs, tags


def run_fit_opto_v2(session_dir: str | Path, out_dir: Optional[str | Path] = None,
                    cross_session: Optional[str | Path] = None, scratch: Optional[str | Path] = None,
                    quick: bool = False, seed: int = 20261128, workers: int = 1,
                    v1_json: Optional[str | Path] = None, v1_model: Optional[str | Path] = None,
                    variants: Optional[list[str]] = None, write: bool = True, t90_mu: float = T90_MU,
                    audio_workers: int = AUDIO_WORKERS, model_name: str = "la2a",
                    log: Callable[[str], None] = print, engine: str = "numpy", device: str = "auto",
                    budget_s: Optional[float] = None) -> dict[str, Any]:
    """Joint fit of the refined opto variants (dynamics probe + main-probe segments).

    ``engine`` "torch" runs the joint fits on the GPU (``opto_torch.fit_joint_job``, ``budget_s``
    seconds per fit, sequentially); the evaluation and the audio-rate checks are unchanged.

    Writes ``opto_fit_v2.json`` / ``opto_fit_v2.md`` and the recommended model
    ``model_la2a_opto.json`` (the previous one is kept as ``model_la2a_opto_v1.json``).
    """
    sdir = Path(session_dir)
    out_dir = Path(out_dir) if out_dir else sdir
    scratch_p = Path(scratch) if scratch else None
    sc = str(scratch_p) if scratch_p else None
    c1dir = Path(cross_session) if cross_session else None
    t_all = time.time()
    c2 = _joint_context(sdir, sc, 1e-12, log)
    c1 = _joint_context(c1dir, sc, 1e-12, log) if c1dir else None
    if engine == "torch":
        from . import opto_torch
        jfn, jextra, fit_workers = opto_torch.fit_joint_job, (device, budget_s, c2), 1
    else:
        jfn, jextra, fit_workers = _fit_joint_job, (), workers
    dirs = {"s2": sdir}
    if c1dir:
        dirs["s1"] = c1dir

    # v1 (dynamics-only fit of the previous session) as a seed and as the baseline
    v1_json = Path(v1_json) if v1_json else out_dir / "opto_fit.json"
    v1rep = json.loads(v1_json.read_text(encoding="utf-8"))
    v1res = v1rep["primary"]["objectives"]["logtime_t90"][v1rep["recommended"]]
    v1flags = dict(dose=bool(v1res["dose"]))
    v1var = make_variant("opto", int(v1res["k"]), **v1flags)
    v1theta = np.asarray(v1res["theta"])
    specs = [(n, f) for n, f in V2_VARIANTS if variants is None or n in variants]

    # stage 1: every variant, seeded with v1 (and the random multistart)
    log(f"stage 1: {len(specs)} joint fits")
    jobs = [(jfn, (str(sdir), sc, f, seed, quick, [(v1flags, v1theta.tolist())], False, t90_mu) + jextra)
            for _, f in specs]
    res1 = _pmap(fit_workers, jobs)
    for (n, _), r in zip(specs, res1):
        log(f"  {n}: objective {r['objective_value']:.4f}, {r['seconds']:.0f} s, {r['evals']} evals")
    # stage 2: polish each variant from its nested (simpler) variants' optima
    log("stage 2: nested polish")
    jobs = []
    for (n, f), r in zip(specs, res1):
        seeds = [(f2, r2["theta"]) for (n2, f2), r2 in zip(specs, res1)
                 if n2 != n and _flags_subset(f2, f)] + [(f, r["theta"])]
        jobs.append((jfn, (str(sdir), sc, f, seed + 1, quick, seeds, True, t90_mu) + jextra))
    res2 = _pmap(fit_workers, jobs)
    fits = []
    for (n, f), r1, r2 in zip(specs, res1, res2):
        best = r2 if r2["objective_value"] < r1["objective_value"] else r1
        best = dict(best, seconds=r1["seconds"] + r2["seconds"], evals=r1["evals"] + r2["evals"],
                    objective_stage1=r1["objective_value"], objective_stage2=r2["objective_value"])
        fits.append(best)
        log(f"  {n}: {r1['objective_value']:.4f} -> {best['objective_value']:.4f}")

    # control-rate evaluation (tight tolerance)
    variants_out: dict[str, Any] = {}
    models: dict[str, dict[str, CompressorParams]] = {}
    orig = {"s2": c2["static"]}
    if c1:
        orig["s1"] = c1["static"]
    models["original (dual, memoryless)"] = orig
    v1name = "v1: opto K=3 +dose (dynamics only)"
    v1par = {"s2": to_params(v1var, unpack(v1var, v1theta), c2["static"])}
    if c1:
        v1par["s1"] = to_params(v1var, unpack(v1var, v1theta), c1["static"])
    models[v1name] = v1par
    variants_out[v1name] = {"control": evaluate_joint_variant(v1var, v1theta, c2, c1), "fit": {
        "name": v1name, "theta": v1theta.tolist(), "seconds": None, "evals": None, "n_params": v1var.n_params,
        "objective_value": None}}
    for (n, f), fit in zip(specs, fits):
        v = make_variant("opto", 3, **f)
        x = np.asarray(fit["theta"])
        variants_out[v.name] = {"control": evaluate_joint_variant(v, x, c2, c1), "fit": fit, "short": n}
        d = unpack(v, x)
        models[v.name] = {"s2": to_params(v, d, c2["static"])}
        if c1:
            models[v.name]["s1"] = to_params(v, d, c1["static"])
    # reference: the original dual model on the control-rate traces
    ref: dict[str, Any] = {}
    for sname, ctx in (("s2", c2), ("s1", c1)):
        if ctx is None:
            continue
        pd = _dual_params_pred(ctx["md"].sim, ctx["static"])
        ref[sname] = {"main": evaluate_main(pd, ctx["md"]),
                      "dyn_pred": {"train_rmse_db": _rmse(_dual_params_pred(ctx["sim"], ctx["static"]), ctx["tr"],
                                                          ctx["tr"].train_idx),
                                   "holdout_rmse_db": _rmse(_dual_params_pred(ctx["sim"], ctx["static"]), ctx["tr"],
                                                            ctx["tr"].holdout_idx)}}
    # audio-rate checks (full probe, both sessions)
    log(f"audio-rate validation: {len(models)} models")
    jobs, tags = _audio_jobs(models, dirs)
    res = _pmap(min(workers, audio_workers), jobs)
    audio: dict[str, dict[str, dict[str, Any]]] = {}
    for (mname, sname, what), r in zip(tags, res):
        audio.setdefault(mname, {}).setdefault(sname, {})[what] = r
    for mname, vd in variants_out.items():
        vd["audio"] = audio[mname]
    ovn = "original (dual, memoryless)"
    rows = variants_out
    scores = rank_variants(rows)
    for n, sc_ in scores.items():
        rows[n]["rank_score"] = sc_
    rec, elig, pool_scores = recommend_v2(rows, v1name)
    rep: dict[str, Any] = {
        "primary_name": sdir.name, "cross_name": c1dir.name if c1dir else None, "seed": seed,
        "weights": {"w_main": W_MAIN, "w_pt": W_PT, "t90_mu": t90_mu},
        "trace": {"n_dyn_train": int(c2["tr"].train_idx.size), "n_dyn_holdout": int(c2["tr"].holdout_idx.size),
                  "n_main_train": int(c2["mt"].train_idx.size), "n_main_points": int(c2["md"].pa.size)},
        "g0": c2["mt"].g0, "variants": rows, "original_control_rate": ref, "ranking": scores,
        "recommended": rec, "eligible": elig, "pool_scores": pool_scores, "v1_name": v1name, "budget": dict(JOINT_BUDGET_QUICK if quick else JOINT_BUDGET),
        "detector_offset_db": c2["off"],
        "original_validation": {sn: audio[ovn][sn]["validation"] for sn in audio[ovn]},
        "original_release": {sn: audio[ovn][sn]["release"] for sn in audio[ovn]},
    }
    # control-rate vs audio-rate agreement for the recommended model
    rv = make_variant("opto", 3, **rows[rec]["fit"]["flags"])
    rp = models[rec]["s2"]
    jobs = [(control_rate_agreement, (rp, c2["tr"], sdir / "02_dynamics" / "probe.wav")),
            (main_control_rate_agreement, (rp, c2["mt"], sdir / "01_main" / "probe.wav")),
            (main_probe_gr_segments, (c2["static"], sdir)), (main_probe_gr_segments, (models[v1name]["s2"], sdir)),
            (main_probe_gr_segments, (rp, sdir))]
    ag = _pmap(min(workers, audio_workers), jobs)
    rep["agreement"] = {"dynamics": ag[0], "main": ag[1]}
    rep["validation_segments"] = {"original (dual, memoryless)": ag[2], v1name: ag[3], rec: ag[4]}
    rep["seconds_total"] = time.time() - t_all
    if write:
        write_outputs_v2(rep, out_dir, models[rec]["s2"], models[v1name]["s2"], model_name)
    return rep


def write_outputs_v2(rep: dict[str, Any], out_dir: str | Path, model: CompressorParams,
                     v1_model: CompressorParams, model_name: str = "la2a") -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    mp = out / f"model_{model_name}_opto.json"
    v1p = out / f"model_{model_name}_opto_v1.json"
    if mp.exists() and not v1p.exists():
        v1p.write_text(mp.read_text(encoding="utf-8"), encoding="utf-8")
    elif not v1p.exists():
        v1p.write_text(json.dumps(v1_model.to_dict(), indent=2), encoding="utf-8")
    model = copy.deepcopy(model)
    model.name = f"{model_name}_opto"
    mp.write_text(json.dumps(model.to_dict(), indent=2), encoding="utf-8")
    paths += [mp, v1p]
    jp = out / "opto_fit_v2.json"
    jp.write_text(json.dumps(_jsonable(rep), indent=1), encoding="utf-8")
    rp = out / "opto_fit_v2.md"
    rp.write_text(format_report_v2(rep), encoding="utf-8")
    paths += [jp, rp]
    return paths


def _t(ms: Any) -> str:
    return "-" if ms is None else f"{ms:.0f}"


def format_report_v2(rep: dict[str, Any]) -> str:
    V = rep["variants"]
    names = list(V)
    rec = rep["recommended"]
    two = rep.get("cross_name") is not None
    L = ["# Opto model v2: joint fit on the dynamics probe and the main probe", ""]
    L.append(
        f"Primary session `{rep['primary_name']}`" + (f", cross session `{rep['cross_name']}` (its own static "
        f"curve, session-2 release parameters, no refit)" if two else "") + ". Training data: the dynamics "
        f"trace ({rep['trace']['n_dyn_train']} samples at 1 ms; random segment + tail held out: "
        f"{rep['trace']['n_dyn_holdout']}) and the main-probe segments (steady carriers: static staircase, "
        f"knee scan, 4 kHz attack and release bursts + tails, distortion steps: {rep['trace']['n_main_train']} "
        f"samples at 1 ms, {rep['trace']['n_main_points']} plateau / burst-end points). Held out: the "
        "dynamics random segment, the main-probe programme-noise segment (validated with the audio-rate "
        "model), sidechain tones / hysteresis sweeps / reference tone (reported, not fitted) and the "
        "cross session. The 8 s static steps fix the static curve; the main-probe GR is the carrier "
        "lock-in relative to the rested gain (see METHODOLOGY section 6).")
    L += ["", "Objective (value^2): log-time weighted dynamics MSE (weight 1/(time since level change + 50 ms)) "
          f"+ {rep['weights']['t90_mu']:g} x mean ln^2(t90 pred/meas) over the 8 matrix and gap cells + {rep['weights']['w_main']:g} x "
          "the same log-time weighted MSE over the main-probe segments (3 ms around segment starts excluded) "
          f"+ {rep['weights']['w_pt']:g} x the mean square of the plateau / burst-end point errors "
          "(last 35 % of each static, knee and distortion step; GR 3..2 ms before the end of each attack and "
          "release burst). Search: random multistart in log space + Nelder-Mead, seeded with the v1 fit; stage 2 "
          "re-polishes each variant from the optima of the simpler nested variants. "
          f"Budget: {rep['budget']}. Total run time {rep['seconds_total']/60:.1f} min.", ""]

    def row_vals(n: str) -> dict[str, Any]:
        r = V[n]
        c = r["control"]
        a = r["audio"]
        g = lambda ses, k: a.get(ses, {}).get("validation", {}).get(k)
        return {
            "k": c["n_params"], "obj": r["fit"].get("objective_value"), "tm": c["main"]["train_rmse_db"],
            "td": c["dyn"]["train_rmse_db"], "ho": c["dyn"]["holdout_rmse_db"],
            "t90": c["dyn"]["t90_error"], "g2": g("s2", "gr_rmse_db"), "c2": g("s2", "corr"),
            "a2": g("s2", "attack_rmse_db"), "r2": g("s2", "release_rmse_db"),
            "p2": g("s2", "program_rmse_db"), "pc2": g("s2", "program_corr"),
            "c1": g("s1", "corr"), "g1": g("s1", "gr_rmse_db"), "a1": g("s1", "attack_rmse_db"), "r1": g("s1", "release_rmse_db"),
            "sec": r["fit"].get("seconds"),
        }

    L += ["## Variants (session 2, control rate; full-probe validation with the audio-rate UniversalCompressor)", "",
          "| variant | params | objective | train RMSE dyn / main dB | held-out random dB | t90 mean/max abs ln | "
          "S2 corr | S2 GR RMSE | S2 attack | S2 release | S2 programme-noise RMSE / corr | S1 corr | S1 GR RMSE | S1 attack | "
          "S1 release | rank score | fit s |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    o2 = {n: row_vals(n) for n in names}
    for n in names:
        x = o2[n]
        te = x["t90"]
        L.append(f"| {n}{' **(recommended)**' if n == rec else ''} | {x['k']} | {_f(x['obj'], 3)} | "
                 f"{x['td']:.3f} / {x['tm']:.3f} | {_f(x['ho'], 3)} | {_f(te['mean_abs_ln'], 2)} / "
                 f"{_f(te['max_abs_ln'], 2)} | {_f(x['c2'], 3)} | {_f(x['g2'], 2)} | {_f(x['a2'], 2)} | "
                 f"{_f(x['r2'], 2)} | {_f(x['p2'], 2)} / {_f(x['pc2'], 2)} | {_f(x['c1'], 3)} | {_f(x['g1'], 2)} | {_f(x['a1'], 2)} | "
                 f"{_f(x['r1'], 2)} | {_f(V[n].get('rank_score'), 2)} | {_f(x['sec'], 0)} |")
    L.append("")
    L.append("Original dual (memoryless) model, same checks:")
    L.append("")
    L.append("| session | corr | GR RMSE dB | attack | release | programme-noise RMSE / corr |")
    L.append("|---|---|---|---|---|---|")
    for sname, od in (rep.get("original_validation") or {}).items():
        L.append(f"| {sname} | {_f(od['corr'], 3)} | {_f(od['gr_rmse_db'], 2)} | {_f(od['attack_rmse_db'], 2)} | "
                 f"{_f(od['release_rmse_db'], 2)} | {_f(od['program_rmse_db'], 2)} / {_f(od['program_corr'], 2)} |")
    L.append("")
    L += ["## Parameters", ""]
    for n in names:
        L.append(f"- {n}: {_ptxt(V[n]['control']['params'])}" + (
            f" (at bound: {'; '.join(V[n]['control']['flags'])})" if V[n]["control"]["flags"] else ""))
    L += ["", f"**Recommended: {rec}.** Rule: a variant is eligible when it keeps the release-memory accuracy of "
          f"the v1 fit (mean / max abs ln t90 error <= {ELIGIBLE_T90_MEAN_LN:g} / {ELIGIBLE_T90_MAX_LN:g} and "
          "held-out random RMSE no worse than v1's); among the eligible variants "
          f"({', '.join(rep.get('eligible') or ['none'])}) the lowest mean rank over held-out random RMSE, t90 "
          "error, full-probe GR / attack / release RMSE of both sessions and the train build-up error wins "
          "(ties -> fewer parameters). The rank score column ranks all variants together.", ""]

    # t90 and gap tables
    def cell_table(group: str, title: str) -> None:
        L.extend([title, ""])
        rows0 = [r for r in V[names[0]]["control"]["dyn"]["tables"]["cells"] if r["group"] == group]
        L.append("| cell | level dBFS | end GR meas | t90 meas | " + " | ".join(names) + " |")
        L.append("|---|---|---|---|" + "---|" * len(names))
        for i, r in enumerate(rows0):
            preds = []
            for n in names:
                rr = [x for x in V[n]["control"]["dyn"]["tables"]["cells"] if x["group"] == group][i]
                preds.append(f"{_t(rr['t90_pred'])} (GR {_f(rr['end_gr_pred'], 1)})")
            L.append(f"| {r['cell']} | {r['level_db']:g} | {_f(r['end_gr_meas'], 2)} | {_t(r['t90_meas'])} | "
                     + " | ".join(preds) + " |")
        L.append("")

    cell_table("matrix", "## t90 (ms) after the burst, matrix cells (predicted, with predicted end GR)")
    cell_table("gap", "## Gap test t90 (ms): -24 dBFS 0.2 s probe after a 5 s hard burst (rested: 187 ms)")
    L += ["## Burst train build-up (8 x 200 ms, end GR last - first, dB) and dynamics RMSE per group", ""]
    first = V[names[0]]["control"]["dyn"]["tables"]["trains"]
    L.append("measured " + ", ".join(f"{_f(t['buildup_meas'], 2)} (analysis {_f(t['buildup_meas_analysis'], 2)})"
                                       for t in first))
    L += ["", "| variant | build-up pred | matrix | gap | train | step | random (held out) |", "|---|---|---|---|---|---|---|"]
    for n in names:
        c = V[n]["control"]["dyn"]
        g = c["group_rmse_db"]
        L.append(f"| {n} | " + ", ".join(_f(t["buildup_pred"], 2) for t in c["tables"]["trains"]) + " | "
                 + " | ".join(_f(g.get(k), 3) for k in ["matrix", "gap", "train", "step", "random"]) + " |")
    L.append("")

    # main-probe tables (control rate)
    L += ["## Main-probe segments, session 2, control rate: RMSE per group (dB) and plateau / burst-end point errors", "",
          "| variant | static | knee | dist | attack | rel burst | rel tail | plateau RMSE | static pts | knee pts | dist pts | "
          "attack ends | rel-burst ends | sc tones (diag) | hyst sweeps (diag) |", "|---|" + "---|" * 14]
    refm = (rep.get("original_control_rate") or {}).get("s2", {}).get("main")
    entries = [("original dual", refm)] if refm else []
    entries += [(n, V[n]["control"]["main"]) for n in names]
    for n, m in entries:
        g, pg, dg = m["group_rmse_db"], m["plateau_group_rmse_db"], m["diagnostic"]
        L.append(f"| {n} | " + " | ".join(_f(g.get(k), 2) for k in ["static", "knee", "dist", "attack", "rel_burst",
                                                                     "rel_tail"])
                 + f" | {_f(m['plateau_rmse_db'], 2)} | " + " | ".join(_f(pg.get(k), 2) for k in
                 ["static", "knee", "dist", "attack", "rel_burst"]) + f" | {_f(dg.get('sc'), 2)} | {_f(dg.get('hyst'), 2)} |")
    L.append("")
    L += ["(sc tones are not in the objective: the model's sidechain filter has no high-frequency emphasis, "
          "the measured GR at 2.5 / 10 kHz is 1 / 3.5 dB above the 1 kHz static curve; the 4 kHz bursts carry a "
          "similar static offset of about 1.4 dB, the same for every variant and for the dual model.)", ""]

    # attack bursts
    for sname, key in (("session 2", "main"), ("session 1", "main_s1")):
        if key not in V[names[0]]["control"]:
            continue
        L += [f"## Attack bursts (4 kHz, -12 dBFS RMS), {sname}: 10-90 % rise time (ms, 1 ms grid) and GR at the "
              "end (dB), control rate", "",
              "| burst ms | meas rise | meas end GR | analysis (Hilbert) attack ms / final GR | " +
              " | ".join(f"{n} rise / end" for n in names) + " |", "|---|---|---|---|" + "---|" * len(names)]
        rows0 = V[names[0]]["control"][key]["attack_bursts"]
        for i, r in enumerate(rows0):
            cells = []
            for n in names:
                pr = V[n]["control"][key]["attack_bursts"][i]["pred"]
                cells.append(f"{pr['t10_90_ms']:.0f} / {pr['end_db']:.1f}")
            L.append(f"| {r['burst_ms']} | {r['meas']['t10_90_ms']:.0f} | {r['meas']['end_db']:.1f} | "
                     f"{_f(r['analysis_attack_ms'], 1)} / {_f(r['analysis_final_gr_db'], 1)} | " + " | ".join(cells) + " |")
        L.append("")

    # release-burst taus (audio rate)
    for sname, lab in (("s2", "session 2"), ("s1", "session 1")):
        if V[names[0]]["audio"].get(sname) is None:
            continue
        L += [f"## Release bursts, {lab}: dominant tau (ms) as the analysis measures it, audio-rate model", ""]
        rows0 = V[names[0]]["audio"][sname]["release"]
        orig_rel = (rep.get("original_release") or {}).get(sname)
        hdr = ["burst ms", "GR end meas", "tau meas"] + (["original"] if orig_rel else []) + names
        L.append("| " + " | ".join(hdr) + " |")
        L.append("|" + "---|" * len(hdr))
        for i, r in enumerate(rows0):
            cells = [str(r["burst_ms"]), _f(r["gr_end_meas_db"], 2), _f(r["dominant_tau_meas_ms"], 0)]
            if orig_rel:
                cells.append(f"{_f(orig_rel[i]['dominant_tau_pred_ms'], 0)} (GR {_f(orig_rel[i]['gr_end_pred_db'], 1)})")
            for n in names:
                rr = V[n]["audio"][sname]["release"][i]
                cells.append(f"{_f(rr['dominant_tau_pred_ms'], 0)} (GR {_f(rr['gr_end_pred_db'], 1)})")
            L.append("| " + " | ".join(cells) + " |")
        L.append("")

    # cross session
    if two:
        L += ["## Cross session (session-1 static curve, session-2 release parameters, no refit), control rate", "",
              "| variant | dyn train RMSE | dyn held-out | t90 mean abs ln | main train RMSE | main plateau RMSE | "
              "attack grp | rel-burst grp | static grp |", "|---|---|---|---|---|---|---|---|---|"]
        for n in names:
            c = V[n]["control"]
            m, dv = c["main_s1"], c["dyn_s1"]
            g = m["group_rmse_db"]
            L.append(f"| {n} | {_f(dv['train_rmse_db'], 3)} | {_f(dv['holdout_rmse_db'], 3)} | "
                     f"{_f(dv['t90_error']['mean_abs_ln'], 2)} | {_f(m['train_rmse_db'], 3)} | "
                     f"{_f(m['plateau_rmse_db'], 2)} | {_f(g.get('attack'), 2)} | {_f(g.get('rel_burst'), 2)} | "
                     f"{_f(g.get('static'), 2)} |")
        L.append("")
    vs = rep.get("validation_segments")
    if vs:
        L += ["## Session 2 full-probe validation 'GR RMSE': which segments carry the error", "",
              "Model GR minus measured GR (dB) at the end (last 35 %) of every static, knee, sidechain-tone and "
              "distortion step (the `_validate_model` measurement: RMS ratio of the recorded and the input "
              "signal against the audio-rate model's mean GR).", "",
              "| group | n | " + " | ".join(f"{m} RMSE / mean" for m in vs) + " |",
              "|---|---|" + "---|" * len(vs)]
        first = next(iter(vs.values()))
        groups = [("static_step", "static steps (8 s)"), ("knee_step", "knee steps (2 s)"),
                  ("sc_tone", "sidechain tones (0.75 s)"), ("dist_step", "distortion steps (0.75 s)")]
        for kind, lab in groups:
            cells = []
            for m, rows in vs.items():
                e = np.array([r["error_db"] for r in rows if r["kind"] == kind])
                cells.append(f"{math.sqrt(float(np.mean(e * e))):.2f} / {float(np.mean(e)):+.2f}")
            L.append(f"| {lab} | {sum(1 for r in first if r['kind'] == kind)} | " + " | ".join(cells) + " |")
        cells = []
        for m, rows in vs.items():
            e = np.array([r["error_db"] for r in rows])
            cells.append(f"{math.sqrt(float(np.mean(e * e))):.2f} / {float(np.mean(e)):+.2f}")
        L.append(f"| all | {len(first)} | " + " | ".join(cells) + " |")
        L += ["", "Largest errors of the recommended model (id, level dBFS, freq Hz, duration s, ref, model, error):", ""]
        rr = sorted(vs[rep["recommended"]], key=lambda r: -abs(r["error_db"]))[:8]
        for r in rr:
            L.append(f"- {r['id']}: {r['level_db']}, {r['freq_hz']}, {r['duration_s']}, ref {r['ref_gr_db']:.2f}, "
                     f"model {r['model_gr_db']:.2f}, error {r['error_db']:+.2f}")
        L.append("")
    ag = rep.get("agreement") or {}
    if ag:
        L += ["## Control rate vs audio rate (recommended model)", "",
              f"- dynamics probe, whole trace: RMS {_f(ag['dynamics']['rms_db'], 4)} dB, max "
              f"{_f(ag['dynamics']['max_db'], 3)} dB over {ag['dynamics']['samples']} samples",
              f"- main probe (sine blocks: static / knee steps, 4 kHz bursts and tails, tones, distortion steps; "
              f"each block from rest, 3 ms around segment starts excluded), `simulate_dynamics` with per-carrier "
              f"detector offsets vs UniversalCompressor: RMS {_f(ag['main']['rms_db'], 4)} dB, max "
              f"{_f(ag['main']['max_db'], 3)} dB over {ag['main']['samples']} samples; the per-segment closed form "
              f"used by the fit (no detector release): RMS {_f(ag['main']['closed_form_rms_db'], 3)} dB, max "
              f"{_f(ag['main']['closed_form_max_db'], 2)} dB (the difference sits in the 5-15 ms after downward "
              "level steps)", ""]
    return "\n".join(L) + "\n"


def finalize_v2(report_json: str | Path, session_dir: str | Path, cross_session: Optional[str | Path],
                out_dir: str | Path, scratch: Optional[str | Path] = None, workers: int = 1,
                audio_workers: int = AUDIO_WORKERS, model_name: str = "la2a",
                log: Callable[[str], None] = print) -> dict[str, Any]:
    """Re-apply the recommendation rule to a saved ``opto_fit_v2.json`` (e.g. after changing the
    rule), re-run the audio-rate checks that depend on the recommended model and write the
    outputs (report, json, recommended model) to ``out_dir``."""
    sdir = Path(session_dir)
    rep = json.loads(Path(report_json).read_text(encoding="utf-8"))
    rows = rep["variants"]
    v1name = rep["v1_name"]
    scores = rank_variants(rows)
    for n, sc_ in scores.items():
        rows[n]["rank_score"] = sc_
    rec, elig, pool_scores = recommend_v2(rows, v1name)
    rep.update({"recommended": rec, "eligible": elig, "pool_scores": pool_scores, "ranking": scores})
    static = _static_for(sdir / "01_main" / "analysis" / "model.json")
    tr = to_cell_units(build_trace(sdir, sdir.name, scratch), static)
    mt = build_main_trace(sdir, sdir.name, static, scratch)

    def model_of(name: str) -> CompressorParams:
        r = rows[name]
        if name == v1name:
            return load_params(sdir / f"model_{model_name}_opto_v1.json")
        vv = make_variant("opto", 3, **r["fit"]["flags"])
        return to_params(vv, r["control"]["params"], static)

    rp, v1p = model_of(rec), model_of(v1name)
    jobs = [(control_rate_agreement, (rp, tr, sdir / "02_dynamics" / "probe.wav")),
            (main_control_rate_agreement, (rp, mt, sdir / "01_main" / "probe.wav")),
            (main_probe_gr_segments, (static, sdir)), (main_probe_gr_segments, (v1p, sdir)),
            (main_probe_gr_segments, (rp, sdir))]
    ag = _pmap(min(workers, audio_workers), jobs)
    rep["agreement"] = {"dynamics": ag[0], "main": ag[1]}
    rep["validation_segments"] = {"original (dual, memoryless)": ag[2], v1name: ag[3], rec: ag[4]}
    write_outputs_v2(rep, out_dir, rp, v1p, model_name)
    return rep
