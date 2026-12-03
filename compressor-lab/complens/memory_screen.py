"""Release-memory screen: a short probe and an analysis that needs no model.

Spec: docs/wizard-design.md, "Revision 6 - memory screen". The screen answers one
question before the long dynamics take is planned: does the unit's release depend
on programme history (optical cells, auto release, vari-mu, ...)?

The probe is a dynamics-probe-style signal (a 1 kHz carrier on a continuous
low-level pilot tone, so the gain can be read by lock-in at any time) with four
cells, all levels relative to the calibration tone (CAL, -18 dBFS RMS, which the
wizard calibrates to about 10 dB gain reduction):

* ``short``  0.1 s burst at CAL, then a tail
* ``rested`` 0.2 s burst at CAL - 6 dB, then a tail (rested probe burst)
* ``long``   5 s burst at CAL, then a tail
* ``hit``    3 s hard hit at CAL + 6 dB, a 0.5 s pilot gap, the same 0.2 s probe
             burst at CAL - 6 dB, then a tail

Metrics (``analysis/memory_screen.json``). The ratios compare recovery times over a
common GR band, so a stateless system gives ~1 whatever GR depth the burst reached
(a plain t90 starts from each burst's own GR and is depth dependent):

* ``duration_ratio``    band time(long) / band time(short)
* ``history_ratio``     band time(probe after the hit) / band time(rested probe)
* ``residual_diff_db``  GR 1 s after the long burst minus GR 1 s after the short one

Band time of a pair: G = the lower of the two GRs at burst end; the time for the GR to fall
from 0.8 G to 0.1 G after the burst end. A pair with G < 1 dB gives no ratio. Any cell with
less than 1 dB of GR makes the verdict inconclusive unless another metric shows memory.
t90 values are kept in the JSON for the report only.

The manifest is a ``complens_dynamics_probe`` manifest (group ``screen``) so that
``dynamics.analyze_dynamics`` does the lock-in and per-burst statistics.
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .audio import write_wav
from .dynamics_probe import DynamicsConfig, DynamicsProbeBuilder

KIND = "complens_memory_screen"
VERSION = 2

DEFAULT_CAL_DB = -18.0       # the wizard's calibration tone level (wizard_engine.CAL_LEVEL_DB)
PILOT_BELOW_CAL_DB = 27.0    # pilot ~27 dB below the calibration level, like the dynamics probe
MID_BELOW_CAL_DB = 6.0       # history pair probe burst level: CAL - 6 dB
HIT_ABOVE_CAL_DB = 6.0       # hard hit: CAL + 6 dB
SHORT_BURST_S = 0.1
LONG_BURST_S = 5.0
PROBE_BURST_S = 0.2
HIT_S = 3.0
HIT_GAP_S = 0.5
INITIAL_REST_S = 8.0
REST_S = 8.0
TAIL_SHORT_S = 9.0
TAIL_RESTED_S = 9.0
TAIL_LONG_S = 15.0           # >= 12 s
TAIL_HIT_S = 13.0
MAX_DURATION_S = 75.0

# Verdict thresholds (provisional; validated on LALA, UADx LA-3A, BUSTERse, Pro-C 2, FetSnap).
MEMORY_RATIO = 1.5           # either ratio >= this: memory
MEMORY_RESIDUAL_DB = 0.5     # residual difference >= this: memory
NONE_RATIO = 1.2             # both ratios < this ...
NONE_RESIDUAL_DB = 0.2       # ... and the residual difference < this: none
MIN_GR_DB = 1.0              # a cell with less GR at burst end cannot be judged
BAND_HI = 0.8                # band time: GR falls from BAND_HI * G ...
BAND_LO = 0.1                # ... to BAND_LO * G

CELL_IDS = {"short": "screen_short", "rested": "screen_rested",
            "long": "screen_long", "hit": "screen_hit"}


# ---------------------------------------------------------------------------
# probe
# ---------------------------------------------------------------------------

class ScreenProbeBuilder(DynamicsProbeBuilder):
    """Dynamics-probe builder with the four screen cells (no model)."""

    def __init__(self, sample_rate: int, cal_db: float = DEFAULT_CAL_DB):
        cfg = DynamicsConfig(sample_rate=sample_rate, channels=1, reduced=True,
                             pilot_db=cal_db - PILOT_BELOW_CAL_DB,
                             initial_rest_s=INITIAL_REST_S, rest_s=REST_S)
        super().__init__(cfg, None)
        self.warnings = []          # "no model" does not apply: the levels are fixed on purpose
        self.cal_db = float(cal_db)
        self.levels_db = {"cal": cal_db, "mid": cal_db - MID_BELOW_CAL_DB,
                          "hit": cal_db + HIT_ABOVE_CAL_DB, "pilot": cfg.pilot_db}

    def _screen_cell(self, role: str, kind: str, dur: float, level: float, tail: float) -> None:
        cid = CELL_IDS[role]
        tags = dict(cell=cid, group="screen")
        self._rest_if_needed(self.dc.carrier_hz, **tags)
        self._emit(kind, [(dur, level)], extra={"role": role}, **tags)
        self._pilot("tail", tail, **tags)


def _build(sample_rate: int, cal_db: float) -> tuple[np.ndarray, dict[str, Any]]:
    from dataclasses import asdict
    b = ScreenProbeBuilder(sample_rate, cal_db)
    lv = b.levels_db
    b.initial_segments()
    b._screen_cell("short", "burst", SHORT_BURST_S, lv["cal"], TAIL_SHORT_S)
    b._screen_cell("rested", "probe_burst", PROBE_BURST_S, lv["mid"], TAIL_RESTED_S)
    b._screen_cell("long", "burst", LONG_BURST_S, lv["cal"], TAIL_LONG_S)
    cid = CELL_IDS["hit"]
    tags = dict(cell=cid, group="screen")
    b._rest_if_needed(b.dc.carrier_hz, **tags)
    b._emit("hard_burst", [(HIT_S, lv["hit"])], extra={"role": "hit"}, **tags)
    b._pilot("pilot_gap", HIT_GAP_S, extra={"gap_s": HIT_GAP_S}, **tags)
    b._emit("probe_burst", [(PROBE_BURST_S, lv["mid"])], extra={"role": "hit_probe"}, **tags)
    b._pilot("tail", TAIL_HIT_S, **tags)

    audio = np.concatenate(b.parts, axis=0).astype(np.float32)
    sr = int(sample_rate)
    manifest = {
        "version": 1, "kind": "complens_dynamics_probe", "sample_rate": sr, "channels": 1,
        "seed": b.dc.seed, "duration": round(audio.shape[0] / sr, 6), "mode": "screen",
        "carrier_hz": b.dc.carrier_hz, "pilot_db": b.dc.pilot_db, "model": None,
        "levels": [], "warnings": [], "segments": b.segments, "config": asdict(b.dc),
        "screen": {"version": VERSION, "cal_db": float(cal_db), "levels_db": dict(lv),
                   "cells": dict(CELL_IDS),
                   "bursts_s": {"short": SHORT_BURST_S, "long": LONG_BURST_S,
                                "probe": PROBE_BURST_S, "hit": HIT_S, "hit_gap": HIT_GAP_S},
                   "tails_s": {"short": TAIL_SHORT_S, "rested": TAIL_RESTED_S,
                               "long": TAIL_LONG_S, "hit": TAIL_HIT_S}},
    }
    return audio, manifest


def build_screen_probe(sample_rate: int = 48000, cal_db: float = DEFAULT_CAL_DB,
                       markers: bool = False) -> tuple[np.ndarray, dict[str, Any]]:
    """(mono float32 audio, manifest). ``markers`` adds the alignment clicks."""
    audio, man = _build(int(sample_rate), float(cal_db))
    if markers:
        from .markers import add_markers
        audio, man = add_markers(audio, man, int(sample_rate))
    return audio, man


def write_screen_probe(out_dir: str | Path, sample_rate: int = 48000,
                       cal_db: float = DEFAULT_CAL_DB, bit_depth: int = 32,
                       markers: bool = True) -> tuple[Path, Path, dict[str, Any]]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    audio, man = build_screen_probe(sample_rate, cal_db, markers=markers)
    if man["duration"] > MAX_DURATION_S:
        raise ValueError(f"screen probe is {man['duration']:.1f} s, over {MAX_DURATION_S:g} s")
    wav = out / "probe.wav"
    js = out / "screen.json"
    write_wav(wav, audio, int(sample_rate), bit_depth=bit_depth)
    js.write_text(json.dumps(man, indent=2), encoding="utf-8")
    return wav, js, man


# ---------------------------------------------------------------------------
# verdict
# ---------------------------------------------------------------------------

def screen_verdict(duration_ratio: Optional[float], history_ratio: Optional[float],
                   residual_diff_db: Optional[float]) -> tuple[str, list[str]]:
    """(verdict, reasons). memory / none / inconclusive (missing metrics never give none)."""
    reasons: list[str] = []
    if duration_ratio is not None and duration_ratio >= MEMORY_RATIO:
        reasons.append(f"duration ratio {duration_ratio:.2f} >= {MEMORY_RATIO:g}")
    if history_ratio is not None and history_ratio >= MEMORY_RATIO:
        reasons.append(f"history ratio {history_ratio:.2f} >= {MEMORY_RATIO:g}")
    if residual_diff_db is not None and residual_diff_db >= MEMORY_RESIDUAL_DB:
        reasons.append(f"residual difference {residual_diff_db:.2f} dB >= {MEMORY_RESIDUAL_DB:g} dB")
    if reasons:
        return "memory", reasons
    if None in (duration_ratio, history_ratio, residual_diff_db):
        return "inconclusive", ["a metric could not be measured (too little gain reduction or "
                                "no recovery found)"]
    if (duration_ratio < NONE_RATIO and history_ratio < NONE_RATIO
            and residual_diff_db < NONE_RESIDUAL_DB):
        return "none", [f"both ratios < {NONE_RATIO:g} and residual difference < "
                        f"{NONE_RESIDUAL_DB:g} dB"]
    return "inconclusive", ["between the no-memory and memory thresholds"]


def _num(v: Any) -> Optional[float]:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) \
        and math.isfinite(v) else None


def band_time(curve: dict[str, list], g_start: float,
              window_s: Optional[float] = None) -> tuple[Optional[float], bool]:
    """(seconds for the GR to fall from BAND_HI*g to BAND_LO*g after the burst end, censored).
    Censored: the low edge was not reached inside the curve, the time is a lower bound
    (the window length). (None, False) when the high edge is not found either."""
    t = np.asarray(curve.get("t_s", []), dtype=np.float64)
    g = np.asarray(curve.get("gr_db", []), dtype=np.float64)
    if t.size < 3 or g_start <= 0.0:
        return None, False
    g = np.minimum.accumulate(g)        # first crossings only; ignore ripple
    hi, lo = BAND_HI * g_start, BAND_LO * g_start

    def cross(level: float) -> Optional[float]:
        idx = np.flatnonzero(g <= level)
        if idx.size == 0:
            return None
        i = int(idx[0])
        if i == 0:
            return float(t[0])
        g0, g1 = g[i - 1], g[i]
        f = 0.0 if g0 == g1 else (g0 - level) / (g0 - g1)
        return float(t[i - 1] + f * (t[i] - t[i - 1]))

    t_hi = cross(hi)
    if t_hi is None:
        return None, False
    t_lo = cross(lo)
    if t_lo is None:
        end = float(t[-1]) if window_s is None else float(window_s)
        return max(end - t_hi, 0.0), True
    return t_lo - t_hi, False


def _ratio(num: Optional[float], den: Optional[float]) -> Optional[float]:
    if num is None or den is None or den <= 0.0:
        return None
    return float(num / den)


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------

def _curve(cell: dict[str, Any]) -> dict[str, list]:
    """GR after the principal burst end: t (s from burst end) and GR (dB)."""
    env = cell.get("envelope") or {}
    dur = _num(cell.get("burst_duration_s")) or 0.0
    t, g = [], []
    for ts, gr in zip(env.get("t_s", []), env.get("gr_db", [])):
        if gr is None or ts is None:
            continue
        ta = float(ts) - dur
        if ta >= 0.0:
            t.append(round(ta, 6))
            g.append(float(gr))
    return {"t_s": t, "gr_db": g}


def _cell_metrics(cell: dict[str, Any]) -> dict[str, Any]:
    keys = ("burst_duration_s", "level_db", "pre_gr_db", "peak_gr_db", "end_gr_db", "t50_ms",
            "t90_ms", "t99_ms", "gr_1s_after_db", "residual_db", "recovery_window_s")
    return {k: cell.get(k) for k in keys}


def analyze_screen(probe_path: str | Path, processed_path: str | Path,
                   manifest_path: Optional[str | Path] = None, channel: int = 0) -> dict[str, Any]:
    """Run the screen analysis on a (probe, recording) pair. Needs no model."""
    from .dynamics import analyze_dynamics
    probe_path = Path(probe_path)
    if manifest_path is None:
        manifest_path = probe_path.with_name("screen.json")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not manifest.get("screen"):
        raise ValueError(f"{manifest_path}: not a screen probe manifest")
    dyn = analyze_dynamics(probe_path, processed_path, manifest_path, channel=channel)
    by = {c["cell"]: c for c in dyn["cells"]}
    warnings = [str(w) for w in dyn.get("warnings", [])]
    cells: dict[str, dict[str, Any]] = {}
    curves: dict[str, dict[str, list]] = {}
    for role, cid in manifest["screen"]["cells"].items():
        c = by.get(cid)
        if c is None or "principal" not in c:
            warnings.append(f"screen cell {cid} has no burst in the analysis")
            continue
        cells[role] = _cell_metrics(c)
        curves[role] = _curve(c)
    cens: list[str] = []
    low: list[str] = []
    gr_end = {r: _num(c.get("end_gr_db")) for r, c in cells.items()}
    for role in ("short", "rested", "long", "hit"):
        g = gr_end.get(role)
        if g is None or g < MIN_GR_DB:
            low.append(role)
            warnings.append(f"cell {role} only reached {_f(g, 1)} dB GR; recalibrate "
                            f"(about 10 dB at the calibration tone)")

    def pair(before: str, after: str) -> tuple[Optional[float], dict[str, Any]]:
        info: dict[str, Any] = {"before": before, "after": after}
        gb, ga = gr_end.get(before), gr_end.get(after)
        if gb is None or ga is None or min(gb, ga) < MIN_GR_DB:
            return None, info
        g = min(gb, ga)
        info.update(g_db=g, hi_db=BAND_HI * g, lo_db=BAND_LO * g)
        tb, _ = band_time(curves.get(before, {}), g)
        win = _num(cells[after].get("recovery_window_s"))
        ta, cen = band_time(curves.get(after, {}), g, win)
        info.update(time_before_ms=None if tb is None else tb * 1000.0,
                    time_after_ms=None if ta is None else ta * 1000.0, censored=cen)
        if cen:
            cens.append(after)
        return _ratio(ta, tb), info

    duration_ratio, band_dur = pair("short", "long")
    history_ratio, band_hist = pair("rested", "hit")
    g_long = _num((cells.get("long") or {}).get("gr_1s_after_db"))
    g_short = _num((cells.get("short") or {}).get("gr_1s_after_db"))
    residual = (None if g_long is None or g_short is None or "short" in low or "long" in low
                else g_long - g_short)
    verdict, reasons = screen_verdict(duration_ratio, history_ratio, residual)
    if low and verdict != "memory":
        verdict = "inconclusive"
        reasons = [f"cell(s) {', '.join(low)} reached less than {MIN_GR_DB:g} dB GR"]
    if cens:
        warnings.append("GR did not fall to the low band edge within the tail after: "
                        + ", ".join(cens) + " (band time is a lower bound)")
    res = {
        "kind": KIND, "version": VERSION, "verdict": verdict, "reasons": reasons,
        "duration_ratio": duration_ratio, "history_ratio": history_ratio,
        "residual_diff_db": residual,
        "thresholds": {"memory_ratio": MEMORY_RATIO, "memory_residual_db": MEMORY_RESIDUAL_DB,
                       "none_ratio": NONE_RATIO, "none_residual_db": NONE_RESIDUAL_DB},
        "t90_ms": {r: _num((cells.get(r) or {}).get("t90_ms")) for r in CELL_IDS},
        "band": {"duration": band_dur, "history": band_hist, "hi_frac": BAND_HI,
                 "lo_frac": BAND_LO},
        "low_gr_cells": low, "censored": cens, "ok": True,
        "cells": cells, "curves": curves,
        "levels_db": manifest["screen"]["levels_db"],
        "sample_rate": dyn.get("sample_rate"), "alignment": dyn.get("alignment"),
        "warnings": warnings,
    }
    if dyn.get("markers") is not None:
        res["markers"] = dyn["markers"]
    return res


def screen_fields(res: dict[str, Any]) -> dict[str, Any]:
    """The take-summary fields."""
    def r(v: Any, nd: int = 3) -> Any:
        return None if v is None else round(float(v), nd)
    return {"verdict": res["verdict"], "duration_ratio": r(res["duration_ratio"]),
            "history_ratio": r(res["history_ratio"]), "residual_diff_db": r(res["residual_diff_db"])}


def save_screen(res: dict[str, Any], out_dir: str | Path) -> Path:
    from .wizard_engine import _write_json
    return _write_json(Path(out_dir) / "memory_screen.json", res)


# ---------------------------------------------------------------------------
# project helpers
# ---------------------------------------------------------------------------

def screen_analysis_path(project: Path, take_id: str) -> Optional[Path]:
    """takes/NN_<take_id>/analysis/memory_screen.json (any NN), or None."""
    root = Path(project) / "takes"
    if not root.is_dir():
        return None
    for d in sorted(root.iterdir()):
        head, _, rest = d.name.partition("_")
        if d.is_dir() and head.isdigit() and rest == take_id:
            p = d / "analysis" / "memory_screen.json"
            if p.exists():
                return p
    return None


def load_screen_summary(project: Path, take_id: str) -> Optional[dict[str, Any]]:
    """{verdict, duration_ratio, history_ratio, residual_diff_db} or None."""
    p = screen_analysis_path(project, take_id)
    if p is None:
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return None
    if d.get("verdict") not in ("memory", "none", "inconclusive") or d.get("ok") is False:
        return None
    # the take must have been analysed ok (markers found, ...) for the verdict to count
    try:
        ts = json.loads((p.parent / "take_summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not ts.get("ok"):
        return None
    return {k: d.get(k) for k in ("verdict", "duration_ratio", "history_ratio", "residual_diff_db")}


def needs_dynamics(verdict: Optional[str]) -> bool:
    """memory and inconclusive (and no verdict yet) mean the dynamics take is required."""
    return verdict != "none"


# ---------------------------------------------------------------------------
# report section
# ---------------------------------------------------------------------------

def _f(v: Any, nd: int = 2, unit: str = "") -> str:
    return "n/a" if v is None else f"{float(v):.{nd}f}{unit}"


def _chart(curves: dict[str, dict], pairs: list[tuple[str, str, str]], title: str) -> str:
    from .report import Chart
    ch = Chart(width=520, height=280, xlog=True)
    ch.title, ch.xlabel, ch.ylabel = title, "time after burst end (s)", "gain reduction (dB)"
    for role, label, color in pairs:
        c = curves.get(role)
        if c and c.get("t_s"):
            ch.add([max(t, 1e-3) for t in c["t_s"]], c["gr_db"], label, color=color)
    return ch.render()


def _dynamics_conclusion(fp: dict[str, Any]) -> tuple[str, str, str]:
    """(duration table html, gap table html, one-sentence conclusion)."""
    rows = []
    for d in fp.get("duration_table", []):
        for r in d["rows"]:
            rows.append(dict(r, depth_db=d.get("nominal_depth_db")))
    rows.sort(key=lambda r: (r["depth_db"] or 0.0, r["duration_s"]))
    dur_html = ("<table class='kv'><tr><th>GR depth dB</th><th>burst s</th><th>t90 ms</th>"
                "<th>t99 ms</th></tr>"
                + "".join(f"<tr><td>{_f(r['depth_db'], 0)}</td><td>{r['duration_s']:g}</td>"
                          f"<td>{_f(r['t90_ms'], 0)}</td>"
                          f"<td>{_f(r['t99_ms'], 0)}</td></tr>" for r in rows) + "</table>")
    g = fp.get("gap_table", {})
    rr = g.get("rested_reference")
    gap_html = ""
    if g.get("rows"):
        gap_html = ("<table class='kv'><tr><th>gap s</th><th>residual at probe dB</th>"
                    "<th>probe t90 ms</th></tr>"
                    + (f"<tr><td>rested</td><td>0</td><td>{_f(rr['t90_ms'], 0)}</td></tr>"
                       if rr else "")
                    + "".join(f"<tr><td>{r['gap_s']:g}</td><td>{_f(r['residual_at_probe_db'], 2)}</td>"
                              f"<td>{_f(r['probe_t90_ms'], 0)}</td></tr>" for r in g["rows"])
                    + "</table>")
    depth0 = rows[0]["depth_db"] if rows else None     # compare burst lengths at one depth
    t = [(r["duration_s"], r["t90_ms"]) for r in rows
         if r.get("t90_ms") and r["depth_db"] == depth0]
    parts = []
    if len(t) >= 2:
        (d0, v0), (d1, v1) = t[0], t[-1]
        at = f" at {depth0:g} dB GR" if depth0 is not None else ""
        parts.append(f"t90{at} goes from {v0:.0f} ms after a {d0:g} s burst to {v1:.0f} ms after a "
                     f"{d1:g} s burst ({v1 / v0:.1f}x)")
    grows = [r for r in g.get("rows", []) if r.get("probe_t90_ms")]
    if rr and rr.get("t90_ms") and grows:
        r0 = min(grows, key=lambda r: r["gap_s"] or 0.0)
        parts.append(f"after a hard hit with a {r0['gap_s']:g} s gap recovery is "
                     f"{r0['probe_t90_ms'] / rr['t90_ms']:.1f}x the rested t90")
    concl = ("; ".join(parts) + ".") if parts else "The dynamics take gives no usable t90 values."
    return dur_html, gap_html, concl


def modelled_summary(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """``{behaviour: {take, variant, passed, gain, reasons}}`` from the fit records of finalize (the
    take whose gate passed wins; else the first)."""
    out: dict[str, dict[str, Any]] = {}
    for rec in records:
        if rec.get("error") or not rec.get("gate"):
            continue
        g = rec["gate"]
        item = {"take": rec["take"], "variant": g.get("variant"), "passed": bool(g.get("passed")),
                "gain": g.get("gain"), "reasons": list(g.get("reasons") or [])}
        cur = out.get(rec["behaviour"])
        if cur is None or (item["passed"] and not cur["passed"]):
            out[rec["behaviour"]] = item
    return out


def release_memory_section(project: Path, rows: list[dict[str, Any]],
                           release_selected: Optional[list[str]] = None,
                           modelled: Optional[dict[str, dict[str, Any]]] = None
                           ) -> tuple[str, dict[str, Any]]:
    """(HTML for the report.html "Release memory" section, summary.json ``memory`` object).

    ``rows`` are the finalize take rows. ``release_selected``: behaviours the unit offers
    (auto / opto) or None. ``modelled``: :func:`modelled_summary` of the memory fits; a behaviour
    whose gate passed turns the M6 note into "modelled (<variant> ...)"."""
    project = Path(project)
    screens: dict[str, Any] = {}
    for row in rows:
        if row.get("probe") != "screen" or not row.get("ok"):
            continue
        p = screen_analysis_path(project, str(row["id"]))
        if p is None:
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            continue
        beh = (row.get("settings") or {}).get("release_behaviour") or "fixed"
        key = str(row["id"])
        screens[key] = {"take": row["id"], "mode": row.get("mode"), "release_behaviour": beh,
                        "settings": row.get("settings"), "verdict": d.get("verdict"),
                        "duration_ratio": d.get("duration_ratio"),
                        "history_ratio": d.get("history_ratio"),
                        "residual_diff_db": d.get("residual_diff_db"),
                        "t90_ms": d.get("t90_ms"), "_curves": d.get("curves", {}),
                        "_reasons": d.get("reasons", [])}
    dyn = []
    for row in rows:
        if row.get("probe") != "dynamics" or not row.get("ok") or not row.get("analysis"):
            continue
        for name in ("dynamics.json", "dynamics_results.json"):
            p = project / row["analysis"] / name
            if p.exists():
                try:
                    res = json.loads(p.read_text(encoding="utf-8"))
                except ValueError:
                    continue
                if res.get("fingerprints"):
                    dyn.append((row, res))
                    break
    verdicts = [s["verdict"] for s in screens.values()]
    if "memory" in verdicts:
        overall = "memory"
    elif "inconclusive" in verdicts:
        overall = "inconclusive"
    elif verdicts:
        overall = "none"
    else:
        overall = None
    notes: list[str] = []
    if overall == "memory":
        if modelled:
            for beh, m in modelled.items():
                gain = f", {m['gain'] * 100:.0f} % better than the plain fit" if _num(m.get("gain")) is not None else ""
                if m["passed"]:
                    notes.append(f"memory detected - modelled ({m['variant']}) for {beh} from take "
                                 f"{m['take']}{gain}; the model's Release selector switches to it")
                else:
                    notes.append(f"memory detected - the memory fit of take {m['take']} ({beh}) failed "
                                 f"the gate ({'; '.join(m['reasons'])}); the plain release is used")
        else:
            notes.append("memory detected - the exported model covers at most a dual / auto release; "
                         "a full programme-dependent (opto) release is not modelled yet (M6)")
    for s in screens.values():
        if s["verdict"] == "none" and s["release_behaviour"] in ("auto", "opto"):
            notes.append(f"{s['release_behaviour']} selected for take {s['take']} but no memory "
                         "detected: fixed-release model used")
    for beh in release_selected or []:
        if overall == "none" and not any(s["release_behaviour"] == beh for s in screens.values()):
            notes.append(f"{beh} release is offered by the unit; no screen was recorded for it "
                         "- fixed-release model used")
    memory: dict[str, Any] = {
        "verdict": overall,
        "screens": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                    for k, v in screens.items()},
        "dynamics_takes": [r["id"] for r, _ in dyn], "notes": notes,
        "modelled": modelled or {},
    }
    if dyn:
        fp = dyn[0][1]["fingerprints"]
        memory["dynamics_conclusion"] = _dynamics_conclusion(fp)[2]

    h = ["<h2>Release memory</h2>"]
    if not screens:
        h.append("<p class='note'>No memory-screen take was analysed.</p>")
    else:
        h.append("<table class='kv'><tr><th>screen take</th><th>release</th><th>verdict</th>"
                 "<th>duration ratio</th><th>history ratio</th><th>residual diff dB</th></tr>")
        for s in screens.values():
            h.append(f"<tr><td>{html.escape(str(s['take']))}</td>"
                     f"<td>{html.escape(str(s['release_behaviour']))}</td>"
                     f"<td><b>{html.escape(str(s['verdict']))}</b></td>"
                     f"<td>{_f(s['duration_ratio'])}</td><td>{_f(s['history_ratio'])}</td>"
                     f"<td>{_f(s['residual_diff_db'])}</td></tr>")
        h.append("</table>")
        h.append("<p class='note'>duration ratio = recovery time after a 5 s burst / after a 0.1 s "
                 "burst; history ratio = the same for a probe burst 0.5 s after a hard hit vs the "
                 "same burst rested (recovery time over a common GR band, 80 % to 10 % of the "
                 "lower starting GR, so depth does not matter); residual diff = GR 1 s after the long burst minus GR 1 s "
                 f"after the short one. Memory: any ratio >= {MEMORY_RATIO:g} or residual >= "
                 f"{MEMORY_RESIDUAL_DB:g} dB; none: both ratios < {NONE_RATIO:g} and residual "
                 f"< {NONE_RESIDUAL_DB:g} dB.</p>")
        for s in screens.values():
            cv = s["_curves"]
            h.append(f"<h3>{html.escape(str(s['take']))}: {html.escape(str(s['verdict']))}</h3>")
            h.append("<div class='grid2'>"
                     + _chart(cv, [("short", "0.1 s burst", "#6fb1ff"),
                                   ("long", "5 s burst", "#ff9d5c")],
                              "Recovery: short vs long burst")
                     + _chart(cv, [("rested", "rested", "#6fb1ff"),
                                   ("hit", "after a hard hit (0.5 s gap)", "#ff9d5c")],
                              "Recovery: rested vs after the hit")
                     + "</div>")
    for row, res in dyn:
        dur_html, gap_html, concl = _dynamics_conclusion(res["fingerprints"])
        h.append(f"<h3>Dynamics take {html.escape(str(row['id']))}</h3>")
        h.append("<div class='grid2'><div><p class='note'>Release time vs burst length</p>"
                 f"{dur_html}</div><div><p class='note'>Gap test</p>{gap_html or '-'}</div></div>")
        h.append(f"<p>{html.escape(concl)}</p>")
    for n in notes:
        h.append(f"<p class='note'><span class='badge'>note</span>{html.escape(n)}</p>")
    return "\n".join(h), memory


def behaviours_section(table: list[dict[str, Any]], records: list[dict[str, Any]],
                       fits: dict[str, Any], default: str) -> str:
    """HTML "Release behaviours" section: one row per behaviour (measured / inferred, source, form,
    objective against the plain fit, gate, flags, device and time) and, per fitted take, t90 after the
    burst against burst length (measured, memory model, plain fit)."""
    h = ["<h2>Release behaviours</h2>"]
    h.append("<table class='kv'><tr><th>behaviour</th><th>status</th><th>source</th><th>form</th>"
             "<th>variant</th><th>objective</th><th>plain objective</th><th>gate</th><th>flags</th>"
             "<th>device, time</th></tr>")
    for r in table:
        if not r.get("device"):
            dev = "-"
        elif r.get("cached"):
            dev = f"cached (orig {_f(r.get('orig_seconds'), 0)} s)"
        else:
            dev = f"{r['device']}, {_f(r.get('seconds'), 0)} s"
        gate = r["gate"] + (": " + "; ".join(r["gate_reasons"]) if r["gate_reasons"] and r["gate"] == "failed" else "")
        label = r["behaviour"] + (" (default)" if r.get("default") else "")
        h.append(f"<tr><td><b>{html.escape(label)}</b></td>"
                 f"<td>{'measured' if r['measured'] else 'inferred (not measured)'}</td>"
                 f"<td>{html.escape(str(r['source']))}</td><td>{html.escape(str(r['form']))}</td>"
                 f"<td>{html.escape(str(r.get('variant') or '-'))}</td>"
                 f"<td>{_f(r.get('objective'), 3)}</td><td>{_f(r.get('plain_objective'), 3)}</td>"
                 f"<td>{html.escape(gate)}</td>"
                 f"<td>{html.escape('; '.join(r['flags']) or '-')}</td><td>{html.escape(dev)}</td></tr>")
    h.append("</table>")
    h.append("<p class='note'>Objective = the log-time weighted GR error (dB) of the dynamics take; the "
             "gate accepts a memory model that improves it by at least 15 % over the plain (single / "
             "combined exponential) fit, lowers the mean |ln t90| error and keeps the held-out RMSE "
             "within 10 % of the plain fit. Parameters at a fit bound are listed in flags and never "
             "block. Inferred behaviours are templates scaled to the fixed release, not measured; "
             "the default behaviour is the one the reference take was recorded at.</p>")
    for r in table:
        if r.get("note"):
            h.append(f"<p class='note'><span class='badge'>{html.escape(r['behaviour'])}</span>"
                     f"{html.escape(r['note'])}</p>")
    for sk in fits.get("skipped", []) or []:
        h.append(f"<p class='note'><span class='badge'>not fitted</span>take {html.escape(str(sk['take']))}: "
                 f"{html.escape(sk['reason'])}</p>")
    if fits.get("error"):
        h.append(f"<p class='note'><span class='badge'>fit stage</span>{html.escape(str(fits['error']))}; "
                 "the plain / inferred releases are used.</p>")
    if not fits.get("enabled", True):
        h.append("<p class='note'>Memory fitting was skipped (--no-fit).</p>")
    elif not fits.get("available", True) and not fits.get("error"):
        h.append("<p class='note'>Memory fitting needs torch, which is not installed; skipped.</p>")
    for rec in records:
        if rec.get("error"):
            h.append(f"<p class='note'><span class='badge'>fit failed</span>take {html.escape(str(rec['take']))}: "
                     f"{html.escape(rec['error'])}</p>")
            continue
        rows = rec.get("t90_vs_burst") or []
        g = rec["gate"]
        h.append(f"<h3>t90 vs burst length: take {html.escape(str(rec['take']))} "
                 f"({html.escape(str(rec['behaviour']))}, {html.escape(str(g.get('variant')))}; "
                 f"gate {'passed' if g.get('passed') else 'failed'})</h3>")
        h.append("<table class='kv'><tr><th>burst ms</th><th>level dBFS</th><th>t90 measured ms</th>"
                 "<th>t90 memory model ms</th><th>t90 plain fit ms</th></tr>"
                 + "".join(f"<tr><td>{r['burst_ms']}</td><td>{_f(r['level_db'], 0)}</td>"
                           f"<td>{_f(r['t90_meas_ms'], 0)}</td><td>{_f(r['t90_pred_ms'], 0)}</td>"
                           f"<td>{_f(r.get('t90_plain_ms'), 0)}</td></tr>"
                           for r in rows if r.get("group") == "matrix") + "</table>")
    return "\n".join(h)


def insert_section(report_path: Path, section_html: str) -> None:
    """Put the section before the Model heading of report.html (else before </body>)."""
    p = Path(report_path)
    s = p.read_text(encoding="utf-8")
    for marker in ("<h2>Model</h2>", "</body>"):
        i = s.find(marker)
        if i >= 0:
            s = s[:i] + section_html + "\n" + s[i:]
            break
    else:
        s += section_html
    p.write_text(s, encoding="utf-8")
