"""Short attack probe and its analysis.

A 4 kHz tone (``AttackConfig.carrier_hz``; 1 kHz floors the rise at about 0.5 ms) sits at a sub-threshold "bed" level (about 10 dB below the
threshold, so the gain reduction is zero but the tone is present for
lock-in / gain measurement). Bursts of 5 ... 500 ms rise from the bed to a level
that the measured model says gives about 6 and 12 dB GR; each burst is followed
by several seconds of bed for recovery. A few steady tones (bed, 6 dB, 12 dB,
6 dB) check that the static curve did not move.

Manifest segment kinds: ``static_step`` and ``attack_burst`` (as in the main
probe) plus ``bed`` and ``recovery`` (sub-threshold tone). ``analyze_attack``
measures per burst the 10-90 % rise of the gain reduction, tau, peak and end
GR, GR at fixed times and the residual GR at the end of the recovery, and per
static tone the GR against the prediction. The full ``analyze`` command is not
meant for this probe (it has no sync noise, no staircase and no release bursts).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .audio import (analytic_envelope, estimate_delay, read_wav, rms_db,
                    shift_signal, smooth, write_wav)
from .dynamics_probe import LevelPlanner, MAX_LEVEL_DB
from .model import CompressorParams, UniversalCompressor
from .signals import iter_segments

VERSION = 1
GR_TIMES_MS = (1.0, 3.0, 10.0, 30.0, 100.0)
RECOVERY_TIMES_S = (0.25, 0.5, 1.0, 2.0)


@dataclass
class AttackConfig:
    sample_rate: int = 48000
    carrier_hz: float = 4000.0
    burst_ms: tuple[float, ...] = (5, 20, 50, 100, 250, 500)
    depths_db: tuple[float, ...] = (6.0, 12.0)
    bed_margin_db: float = 10.0       # bed sits this far below the threshold
    lead_in_s: float = 1.0
    pre_bed_s: float = 1.0            # bed before the first burst
    recover_s: float = 3.0            # bed after each burst
    static_s: float = 3.5
    static_gap_s: float = 1.0
    ramp_s: float = 0.00025           # bed <-> burst amplitude transition
    tail_s: float = 1.0
    max_level_db: float = -4.0


def plan_levels(params: CompressorParams, cfg: AttackConfig) -> dict[str, Any]:
    """Bed level and burst levels (sine RMS dBFS) from the model's static curve.

    The depth is defined relative to the bed: GR(level) - GR(bed) = depth, so a
    static curve with a small pedestal below the threshold does not shift the
    target.
    """
    pl = LevelPlanner(params, cfg.sample_rate, cfg.carrier_hz, channels=1)
    bed = round(pl.threshold_margin_db(0.0) - cfg.bed_margin_db, 3)
    gr_bed = pl.gr_at(bed)
    out = []
    for depth in cfg.depths_db:
        lo, hi = bed, cfg.max_level_db
        if pl.gr_at(hi) - gr_bed < depth:
            lvl = hi
        else:
            for _ in range(48):
                mid = 0.5 * (lo + hi)
                if pl.gr_at(mid) - gr_bed >= depth:
                    hi = mid
                else:
                    lo = mid
            lvl = round(hi, 3)
        out.append({"depth_db": depth, "level_db": lvl,
                    "predicted_gr_db": round(pl.gr_at(lvl) - gr_bed, 3)})
    return {"bed_db": bed, "bed_gr_db": round(gr_bed, 3), "levels": out,
            "threshold_db": params.threshold_db, "ratio": params.ratio}


def _amp(level_db: float) -> float:
    return 10.0 ** (level_db / 20.0) * math.sqrt(2.0)


def build_attack_probe(params: CompressorParams, cfg: Optional[AttackConfig] = None
                       ) -> tuple[np.ndarray, dict[str, Any]]:
    cfg = cfg or AttackConfig()
    sr = cfg.sample_rate
    plan = plan_levels(params, cfg)
    bed_db = plan["bed_db"]
    parts: list[np.ndarray] = []
    segs: list[dict[str, Any]] = []
    pos = [0]

    def add(x: np.ndarray, kind: str, level_db: Optional[float], **extra: Any) -> None:
        segs.append({"id": f"{kind}_{len(segs):03d}", "kind": kind,
                     "start": round(pos[0] / sr, 9),
                     "duration": round(x.size / sr, 9), "level_db": level_db, **extra})
        parts.append(x)
        pos[0] += x.size

    def silence(sec: float, kind: str) -> None:
        add(np.zeros(int(round(sec * sr))), kind, None)

    def tone(n: int, level_db: float, fade_in: float, fade_out: float) -> np.ndarray:
        x = np.sin(2.0 * np.pi * cfg.carrier_hz * np.arange(n) / sr) * _amp(level_db)
        a, b = int(round(fade_in * sr)), int(round(fade_out * sr))
        if a > 1:
            x[:a] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(a) / a)
        if b > 1:
            x[n - b:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(b) / b)
        return x

    silence(cfg.lead_in_s, "lead_in")
    # steady tones: bed (baseline gain), 6 dB, 12 dB, 6 dB again (after the deep one)
    d_lo, d_hi = plan["levels"][0], plan["levels"][-1]
    static = [(bed_db, 0.0, "bed", "up"), (d_lo["level_db"], d_lo["predicted_gr_db"], "d_lo", "up"),
              (d_hi["level_db"], d_hi["predicted_gr_db"], "d_hi", "up"),
              (d_lo["level_db"], d_lo["predicted_gr_db"], "d_lo", "down")]
    for lvl, pred, tag, direction in static:
        add(tone(int(round(cfg.static_s * sr)), lvl, 0.002, 0.01), "static_step", lvl,
            freq_hz=cfg.carrier_hz, waveform="sine", direction=direction, tag=tag,
            predicted_gr_db=pred)
        silence(cfg.static_gap_s, "gap")

    # burst section: one continuous, phase-continuous carrier with an amplitude envelope
    plan_units = [(d, ms) for d in plan["levels"] for ms in cfg.burst_ms]
    pre_n = int(round(cfg.pre_bed_s * sr))
    rec_n = int(round(cfg.recover_s * sr))
    burst_ns = [int(round(ms * 0.001 * sr)) for _, ms in plan_units]
    total = pre_n + sum(burst_ns) + rec_n * len(plan_units)
    env = np.full(total, _amp(bed_db))
    ramp = max(2, int(round(cfg.ramp_s * sr)))
    w = 0.5 - 0.5 * np.cos(np.pi * np.arange(ramp) / ramp)
    cursor = pre_n
    layout = []
    for (d, ms), n in zip(plan_units, burst_ns):
        a_bed, a_hi = _amp(bed_db), _amp(d["level_db"])
        env[cursor:cursor + n] = a_hi
        env[cursor:cursor + ramp] = a_bed + (a_hi - a_bed) * w
        env[cursor + n - ramp:cursor + n] = a_bed + (a_hi - a_bed) * w[::-1]
        layout.append((cursor, n, d, ms))
        cursor += n + rec_n
    sec = np.sin(2.0 * np.pi * cfg.carrier_hz * np.arange(total) / sr) * env
    sec[:ramp] *= w
    sec[-ramp:] *= w[::-1]
    add(sec[:pre_n], "bed", bed_db, freq_hz=cfg.carrier_hz)
    for cur, n, d, ms in layout:
        add(sec[cur:cur + n], "attack_burst", d["level_db"], duration_ms=ms,
            freq_hz=cfg.carrier_hz, bed_db=bed_db, depth_db=d["depth_db"],
            predicted_gr_db=d["predicted_gr_db"])
        add(sec[cur + n:cur + n + rec_n], "recovery", bed_db, freq_hz=cfg.carrier_hz)
    silence(cfg.tail_s, "tail")

    audio = np.concatenate(parts)[:, None]
    manifest = {
        "version": 1, "kind": "complens_probe", "probe_type": "attack",
        "sample_rate": sr, "channels": 1,
        "duration": round(audio.shape[0] / sr, 6), "lead_in_s": cfg.lead_in_s,
        "segments": segs,
        "plan": plan,
        "config": {"carrier_hz": cfg.carrier_hz, "recover_s": cfg.recover_s,
                   "pre_bed_s": cfg.pre_bed_s, "static_s": cfg.static_s,
                   "ramp_s": cfg.ramp_s},
    }
    return audio, manifest


def write_attack_probe(out_dir: str | Path, params: CompressorParams,
                       cfg: Optional[AttackConfig] = None, markers: bool = True,
                       bit_depth: int = 32) -> tuple[Path, Path, dict[str, Any]]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    audio, manifest = build_attack_probe(params, cfg)
    if markers:
        from .markers import add_markers
        audio, manifest = add_markers(audio, manifest, manifest["sample_rate"])
    peak = float(np.max(np.abs(audio)))
    manifest["peak_dbfs"] = round(20.0 * math.log10(max(peak, 1e-12)), 3)
    wav, js = out / "probe.wav", out / "probe.json"
    write_wav(wav, audio, manifest["sample_rate"], bit_depth=bit_depth)
    js.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return wav, js, manifest


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------

def _gain_db(env_o: np.ndarray, env_i: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(env_o, 1e-9) / np.maximum(env_i, 1e-9))


def _crossing(t: np.ndarray, y: np.ndarray, level: float) -> float:
    idx = np.flatnonzero(y >= level)
    if idx.size == 0:
        return float("nan")
    i = int(idx[0])
    if i == 0:
        return float(t[0])
    y0, y1 = y[i - 1], y[i]
    f = (level - y0) / (y1 - y0) if y1 != y0 else 0.0
    return float(t[i - 1] + f * (t[i] - t[i - 1]))


def rise_metrics(t_s: np.ndarray, gr: np.ndarray) -> dict[str, Any]:
    """10-90 % rise of a gain-reduction curve (relative to its own peak)."""
    peak = float(np.max(gr)) if gr.size else 0.0
    if gr.size < 8 or peak < 0.3:
        return {"rise_ms": None, "tau_ms": None, "t10_ms": None, "t90_ms": None}
    t10 = _crossing(t_s, gr, 0.1 * peak) * 1000.0
    t90 = _crossing(t_s, gr, 0.9 * peak) * 1000.0
    rise = t90 - t10
    return {"rise_ms": round(rise, 4), "tau_ms": round(rise / math.log(9.0), 4),
            "t10_ms": round(t10, 4), "t90_ms": round(t90, 4)}


class _Source:
    """Aligned access to a rendered/recorded signal in probe time."""

    def __init__(self, rec: np.ndarray, sr: int, delay_at):
        self.rec, self.sr, self.delay_at = rec, sr, delay_at

    def get(self, a: int, b: int) -> np.ndarray:
        """Samples [a, b) of the probe timeline (zero padded outside)."""
        n = b - a
        d = self.delay_at(0.5 * (a + b))
        di = int(math.floor(d))
        pad = 4
        s0 = a + di - pad
        seg = np.zeros(n + 2 * pad)
        lo, hi = max(s0, 0), min(s0 + seg.size, self.rec.size)
        if hi > lo:
            seg[lo - s0:hi - s0] = self.rec[lo:hi]
        frac = d - di
        if abs(frac) > 1e-9:
            seg = shift_signal(seg, -frac)
        return seg[pad:pad + n]


def _measure(probe: np.ndarray, src: _Source, manifest: dict[str, Any],
             smooth_s: float = 0.00015) -> dict[str, Any]:
    sr = src.sr
    x = probe[:, 0]
    segs = manifest["segments"]
    static_rows = []
    base_gain = None
    for s in iter_segments(manifest, "static_step"):
        a, b = int(round(s["start"] * sr)), int(round((s["start"] + s["duration"]) * sr))
        n = b - a
        t0 = a + int(0.6 * n)
        xi, yo = x[t0:b], src.get(t0, b)
        g = rms_db(yo) - rms_db(xi)
        static_rows.append({"id": s["id"], "tag": s.get("tag"), "direction": s.get("direction"),
                            "level_db": s["level_db"], "gain_db": round(g, 4),
                            "predicted_gr_db": s.get("predicted_gr_db")})
        if s.get("tag") == "bed" and base_gain is None:
            base_gain = g
    if base_gain is None and static_rows:
        base_gain = static_rows[0]["gain_db"]
    for r in static_rows:
        r["gr_db"] = round(base_gain - r["gain_db"], 3) if base_gain is not None else None
        if r["gr_db"] is not None and r["predicted_gr_db"] is not None:
            r["error_db"] = round(r["gr_db"] - r["predicted_gr_db"], 3)

    bursts = []
    rec_s = float(manifest.get("config", {}).get("recover_s", 3.0))
    pre_s, win = 0.15, max(3, int(smooth_s * sr) | 1)
    for i, s in enumerate(segs):
        if s["kind"] != "attack_burst":
            continue
        a = int(round(s["start"] * sr))
        n = int(round(s["duration"] * sr))
        pre, post = int(pre_s * sr), int(rec_s * sr) + int(0.05 * sr)
        lo = max(0, a - pre)
        hi = min(x.size, a + n + post)
        xi, yo = x[lo:hi], src.get(lo, hi)
        g = _gain_db(analytic_envelope(yo), analytic_envelope(xi))
        o = a - lo
        g0 = float(np.median(g[o - int(0.1 * sr):o - int(0.01 * sr)]))
        gr = g0 - g
        body = smooth(gr[o:o + n], win)
        core = body[:max(8, n - int(0.001 * sr))]
        t = np.arange(core.size) / sr
        met = rise_metrics(t, np.maximum(core, 0.0))
        k = max(3, core.size // 5)
        peak = float(np.max(core))
        end_gr = float(np.median(core[-k:]))
        # settled: the GR at 70 % of the burst is already within 3 % of the end value
        # (a curve still rising at the end of a short burst is not a plateau)
        gr70 = float(core[int(0.7 * (core.size - 1))])
        settled = bool(gr70 >= 0.97 * end_gr)
        gr_at = {}
        for tm in GR_TIMES_MS:
            if tm * 0.001 <= t[-1]:
                gr_at[f"{tm:g}"] = round(float(np.interp(tm * 0.001, t, core)), 3)
        # recovery: median over 20 ms windows
        rec_gr = {}
        base = o + n
        for tm in RECOVERY_TIMES_S:
            j = base + int(tm * sr)
            if j + int(0.02 * sr) <= gr.size - int(0.05 * sr):
                rec_gr[f"{tm:g}"] = round(float(np.median(gr[j:j + int(0.02 * sr)])), 3)
        e = base + int(rec_s * sr)
        resid = None
        if e - int(0.1 * sr) <= gr.size:
            resid = round(float(np.median(gr[max(base, e - int(0.4 * sr)):e - int(0.1 * sr)])), 3)
        bursts.append({
            "id": s["id"], "duration_ms": s.get("duration_ms"),
            "depth_db": s.get("depth_db"), "level_db": s["level_db"],
            "predicted_gr_db": s.get("predicted_gr_db"),
            "peak_gr_db": round(peak, 3), "end_gr_db": round(end_gr, 3),
            "plateau": bool(peak > 0.3 and end_gr >= 0.9 * peak and settled),
            "baseline_gain_db": round(g0, 4),
            "gr_at_ms": gr_at, "recovery_gr_db": rec_gr, "residual_gr_db": resid,
            **met,
        })
    return {"baseline_gain_db": None if base_gain is None else round(base_gain, 4),
            "static": static_rows, "bursts": bursts}


def _summary(bursts: list[dict[str, Any]], min_ms: float = 50.0) -> list[dict[str, Any]]:
    out = []
    for d in sorted({b["depth_db"] for b in bursts if b["depth_db"] is not None}):
        good = [b for b in bursts if b["depth_db"] == d and b["plateau"]
                and b["duration_ms"] >= min_ms and b["rise_ms"] is not None]
        row: dict[str, Any] = {"depth_db": d, "n": len(good)}
        if good:
            row["rise_ms"] = round(float(np.median([b["rise_ms"] for b in good])), 4)
            row["tau_ms"] = round(float(np.median([b["tau_ms"] for b in good])), 4)
            row["end_gr_db"] = round(float(np.median([b["end_gr_db"] for b in good])), 3)
        out.append(row)
    return out


def analyze_attack(probe_path: str | Path, recorded_path: str | Path,
                   manifest_path: Optional[str | Path] = None,
                   model: Optional[CompressorParams] = None,
                   ref_release_ms: Optional[float] = None) -> dict[str, Any]:
    probe, sr = read_wav(probe_path)
    rec, rsr = read_wav(recorded_path)
    if sr != rsr:
        raise ValueError(f"sample rate mismatch: probe {sr} Hz, recording {rsr} Hz")
    mp = Path(manifest_path) if manifest_path else Path(probe_path).with_name("probe.json")
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    if manifest.get("probe_type") != "attack":
        raise ValueError(f"{mp}: not an attack probe manifest")
    r0 = rec[:, 0]
    mk = None
    delay_at = None
    if manifest.get("markers"):
        from .markers import find_markers
        mk = find_markers(rec, manifest, sr)
        if mk.get("found"):
            s_c = float(np.mean(manifest["markers"]["start"]["samples"]))
            e_c = float(np.mean(manifest["markers"]["end"]["samples"]))
            l0, l1 = float(mk["latency_start_samples"]), float(mk["latency_end_samples"])
            delay_at = lambda p, s_c=s_c, e_c=e_c, l0=l0, l1=l1: l0 + (l1 - l0) * (p - s_c) / (e_c - s_c)
    if delay_at is None:
        first = next(iter_segments(manifest, "static_step"))
        al = estimate_delay(probe[:, 0], r0, sr, max_delay_s=2.0, search_s=6.0,
                            start_s=first["start"])
        d = float(al.delay_samples)
        delay_at = lambda p, d=d: d
    n = min(probe.shape[0], int(manifest["duration"] * sr) + 1)
    probe = probe[:n]
    res = _measure(probe, _Source(r0, sr, delay_at), manifest)
    result: dict[str, Any] = {
        "version": VERSION, "kind": "complens_attack",
        "probe": str(probe_path), "recorded": str(recorded_path), "sample_rate": sr,
        "markers": mk, "plan": manifest.get("plan"),
        "latency_samples": round(float(delay_at(0.0)), 3),
        **res, "summary": _summary(res["bursts"]),
    }
    if model is not None:
        # Reference render: the model's static curve and attack, but a single
        # exponential release at the take's panel release (settings.json
        # "release_ms", else 100 ms, or ref_release_ms), so the end GR and the
        # residual compare with a take recorded at that release setting.
        if ref_release_ms is None:
            ref_release_ms = 100.0
            sj = Path(recorded_path).parent / "settings.json"
            if sj.exists():
                try:
                    v = json.loads(sj.read_text(encoding="utf-8")).get("release_ms")
                    if isinstance(v, (int, float)) and v > 0:
                        ref_release_ms = float(v)
                except (ValueError, OSError):
                    pass
        model = replace(model, release_mode="single", release_ms=float(ref_release_ms),
                        release_lin_db_s=0.0, hold_ms=0.0)
        m = UniversalCompressor(model, sr, channels=1)
        y, _ = m.process(probe)
        mres = _measure(probe, _Source(y[:, 0], sr, lambda p: 0.0), manifest)
        result["model"] = {"baseline_gain_db": mres["baseline_gain_db"], "static": mres["static"],
                           "bursts": mres["bursts"], "summary": _summary(mres["bursts"]),
                           "attack_ms": model.attack_ms, "release_ms": model.release_ms,
                           "ref_release_ms": float(ref_release_ms)}
    return result


def _fmt(v: Any, nd: int = 2) -> str:
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def attack_report_md(res: dict[str, Any]) -> str:
    L = ["# Attack probe report", "",
         f"Probe: `{res['probe']}`  recording: `{res['recorded']}`", ""]
    mk = res.get("markers")
    if mk and mk.get("found"):
        L.append(f"Markers: latency {mk['latency_start_samples']:.2f} / "
                 f"{mk['latency_end_samples']:.2f} samples, drift {mk['drift_ppm']:+.2f} ppm.")
    else:
        L.append("Markers: not used or not found (alignment by cross-correlation).")
    L += ["", "## Summary (bursts >= 50 ms that reach a plateau)", "",
          "| depth dB | n | rise 10-90 ms | tau ms | end GR dB |", "|---|---|---|---|---|"]
    mod = {r["depth_db"]: r for r in res.get("model", {}).get("summary", [])}
    for r in res["summary"]:
        L.append(f"| {r['depth_db']:g} | {r['n']} | {_fmt(r.get('rise_ms'), 3)} | "
                 f"{_fmt(r.get('tau_ms'), 3)} | {_fmt(r.get('end_gr_db'))} |")
    if mod:
        L += ["", f"Model (attack {res['model']['attack_ms']} ms, release "
                  f"{res['model']['release_ms']} ms) on the same signal:", "",
              "| depth dB | rise 10-90 ms | tau ms | end GR dB |", "|---|---|---|---|"]
        for d, r in mod.items():
            L.append(f"| {d:g} | {_fmt(r.get('rise_ms'), 3)} | {_fmt(r.get('tau_ms'), 3)} | "
                     f"{_fmt(r.get('end_gr_db'))} |")
    L += ["", "## Static check (GR relative to the bed tone)", "",
          "| tag | dir | level dBFS | GR dB | predicted dB | error dB |", "|---|---|---|---|---|---|"]
    for r in res["static"]:
        L.append(f"| {r['tag']} | {r['direction']} | {r['level_db']:.2f} | {_fmt(r.get('gr_db'))} | "
                 f"{_fmt(r.get('predicted_gr_db'))} | {_fmt(r.get('error_db'))} |")
    L += ["", "## Bursts", "",
          "| depth | ms | rise ms | tau ms | peak GR | end GR | plateau | GR at "
          + " / ".join(f"{t:g}" for t in GR_TIMES_MS) + " ms | residual GR before next |",
          "|---|---|---|---|---|---|---|---|---|"]
    for b in res["bursts"]:
        ga = " / ".join(_fmt(b["gr_at_ms"].get(f"{t:g}"), 1) for t in GR_TIMES_MS)
        L.append(f"| {b['depth_db']:g} | {b['duration_ms']:g} | {_fmt(b['rise_ms'], 3)} | "
                 f"{_fmt(b['tau_ms'], 3)} | {b['peak_gr_db']:.2f} | {b['end_gr_db']:.2f} | "
                 f"{'yes' if b['plateau'] else 'no'} | {ga} | {_fmt(b['residual_gr_db'])} |")
    L += ["", "Rise is measured from the smoothed GR (0.15 ms moving average) against its own "
              "peak; bursts shorter than a few attack times do not reach a plateau and are "
              "excluded from the summary (plateau = GR at 70 % of the burst within 3 % of "
              "the end GR). The carrier frequency limits the resolution (1 kHz: about "
              "0.5 ms, 4 kHz: about 0.2 ms). `residual GR` is the gain reduction left at the end "
              "of the recovery bed (should be near 0).", ""]
    return "\n".join(L)


def save_attack(res: dict[str, Any], out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jp, mp = out / "attack.json", out / "attack_report.md"
    jp.write_text(json.dumps(res, indent=2), encoding="utf-8")
    mp.write_text(attack_report_md(res), encoding="utf-8")
    return jp, mp
