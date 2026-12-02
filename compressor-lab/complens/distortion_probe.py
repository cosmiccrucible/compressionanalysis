"""Distortion-during-gain-reduction probe and its analysis.

Probe: for each carrier (default 100 Hz and 1 kHz) one continuous, phase-continuous
ascending staircase of sine steps (1.5 s each, 20 ms raised-cosine level
transitions) from 30 dB below the threshold to about 14 dB gain reduction (GR).
Steps are 2 dB apart, and 1 dB apart in the straddle region (3 dB below the
threshold up to 6 dB GR). Levels (sine RMS dBFS) come from the measured model's
static curve through ``LevelPlanner``. 8 s of silence separates the carriers (it
is also the noise-floor measurement). Ascending only, so the release does not
matter (a long release, 1.2 s, keeps the low-frequency gain ripple small).

Analysis (``analyze_distortion``): per step, coherent harmonics H1..H10 (those below 0.49 x the sample rate) of the
settled last second (an integer number of carrier periods, Hann window, FFT bins
that hit the harmonics exactly). Harmonics are kept as complex numbers relative to
the fundamental and phase-referenced (``h_k = c_k conj(c_1/|c_1|)^k / |c_1|``), so
they do not depend on the latency and can be subtracted between takes.

Separation of the gain-reduction (GR) element from the rest of the circuit:

* method 1 (``m1_in``, ``m1_out``), needs a bypass take (COMPRESSOR switch out)
  of the same probe. ``m1_in`` subtracts the bypass harmonics at the same INPUT
  level (input-stage reference); ``m1_out`` subtracts the bypass harmonics
  interpolated (complex, versus level) at the compressed take's OUTPUT level
  (output-stage reference). Both assume the circuit contributions are small and
  add (no products between the stage and the GR element). The headline is the
  input-stage reference; the difference between the two is the uncertainty.
* method 2 (``m2``), single take: the circuit term is extrapolated in level from the
  last sub-threshold steps with the memoryless power law (relative harmonic k grows
  like level^(k-1), complex coefficient fitted by least squares) and subtracted from
  the steps above.

A value is flagged (``flagged``) when the THD it is built from is below twice the
noise floor of the same estimator (measured in the silence between the carriers).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .audio import estimate_delay, read_wav, write_wav
from .dynamics_probe import LevelPlanner
from .model import CompressorParams
from .signals import iter_segments

VERSION = 1
NH = 10                      # harmonics analysed (H1..H10 (those below 0.49 x the sample rate))
CHI2_MAX = 3.0              # reduced chi2 limit of the level^(k-1) law on the fit steps
FLOOR_FACTOR = 2.0           # THD must exceed this multiple of the noise floor
SETTLE_GUARD_S = 0.05        # window ends this long before the end of a step


@dataclass
class DistortionConfig:
    sample_rate: int = 48000
    carriers_hz: tuple[float, ...] = (100.0, 1000.0)
    step_s: float = 1.5
    ramp_s: float = 0.02
    start_below_db: int = 30          # first step, dB below the threshold
    fine_from_db: int = -3            # fine (1 dB) region starts here, rel. threshold
    fine_to_gr_db: float = 6.0        # ... up to this GR
    end_gr_db: float = 14.0           # last step is the one closest to this GR
    coarse_db: int = 2
    fine_db: int = 1
    gap_s: float = 8.0
    lead_in_s: float = 1.0
    tail_s: float = 1.0
    max_level_db: float = -4.0
    window_s: float = 1.0             # analysis window (integer periods)


def plan_carrier(params: CompressorParams, cfg: DistortionConfig, f: float) -> dict[str, Any]:
    pl = LevelPlanner(params, cfg.sample_rate, f, channels=1)
    thr = pl.threshold_margin_db(0.0)       # sine RMS level at which the detector peak = threshold
    low = thr - cfg.start_below_db
    gr_low = pl.gr_at(low)

    def gr_rel(rel: float) -> float:
        return pl.gr_at(thr + rel) - gr_low

    lo, hi = float(cfg.fine_from_db), 60.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if gr_rel(mid) >= cfg.fine_to_gr_db:
            hi = mid
        else:
            lo = mid
    fine_end = int(math.ceil(hi))
    rels = [(r, "coarse") for r in range(-cfg.start_below_db, cfg.fine_from_db, cfg.coarse_db)]
    rels += [(r, "fine") for r in range(cfg.fine_from_db, fine_end + 1, cfg.fine_db)]
    r = fine_end + cfg.coarse_db
    top: list[tuple[int, str]] = []
    while thr + r <= cfg.max_level_db:
        top.append((r, "coarse"))
        if gr_rel(r) >= cfg.end_gr_db:
            break
        r += cfg.coarse_db
    if len(top) >= 2 and (abs(gr_rel(top[-2][0]) - cfg.end_gr_db)
                          < abs(gr_rel(top[-1][0]) - cfg.end_gr_db)):
        top.pop()
    rels += top
    steps = []
    for i, (rel, region) in enumerate(rels):
        lvl = round(thr + rel, 3)
        steps.append({"step": i, "rel_threshold_db": rel, "region": region, "level_db": lvl,
                      "predicted_gr_db": round(pl.gr_at(lvl) - gr_low, 3)})
    return {"freq_hz": f, "threshold_level_db": round(thr, 3), "gr_low_db": round(gr_low, 3),
            "steps": steps}


def _amp(level_db: float) -> float:
    return 10.0 ** (level_db / 20.0) * math.sqrt(2.0)


def build_distortion_probe(params: CompressorParams, cfg: Optional[DistortionConfig] = None
                           ) -> tuple[np.ndarray, dict[str, Any]]:
    cfg = cfg or DistortionConfig()
    sr = cfg.sample_rate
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

    n_step = int(round(cfg.step_s * sr))
    ramp = max(2, int(round(cfg.ramp_s * sr)))
    w = 0.5 - 0.5 * np.cos(np.pi * np.arange(ramp) / ramp)
    plans = []
    silence(cfg.lead_in_s, "lead_in")
    for ci, f in enumerate(cfg.carriers_hz):
        plan = plan_carrier(params, cfg, f)
        plans.append(plan)
        amps = [_amp(s["level_db"]) for s in plan["steps"]]
        env = np.empty(n_step * len(amps))
        prev = 0.0
        for i, a in enumerate(amps):
            seg = np.full(n_step, a)
            seg[:ramp] = prev + (a - prev) * w
            env[i * n_step:(i + 1) * n_step] = seg
            prev = a
        env[-ramp:] *= w[::-1]
        sine = np.sin(2.0 * np.pi * f * np.arange(env.size) / sr) * env
        for i, s in enumerate(plan["steps"]):
            add(sine[i * n_step:(i + 1) * n_step], "stair_step", s["level_db"],
                freq_hz=f, carrier_index=ci, step_index=i,
                rel_threshold_db=s["rel_threshold_db"], region=s["region"],
                predicted_gr_db=s["predicted_gr_db"], waveform="sine")
        if ci < len(cfg.carriers_hz) - 1:
            silence(cfg.gap_s, "carrier_gap")
    silence(cfg.tail_s, "tail")
    audio = np.concatenate(parts)[:, None]
    manifest = {
        "version": 1, "kind": "complens_probe", "probe_type": "distortion",
        "sample_rate": sr, "channels": 1,
        "duration": round(audio.shape[0] / sr, 6), "lead_in_s": cfg.lead_in_s,
        "segments": segs,
        "plan": {"threshold_db": params.threshold_db, "ratio": params.ratio, "carriers": plans},
        "config": {"carriers_hz": list(cfg.carriers_hz), "step_s": cfg.step_s,
                   "ramp_s": cfg.ramp_s, "window_s": cfg.window_s, "gap_s": cfg.gap_s,
                   "recommended_attack_ms": 1.0, "recommended_release_s": 1.2},
    }
    return audio, manifest


def write_distortion_probe(out_dir: str | Path, params: CompressorParams,
                           cfg: Optional[DistortionConfig] = None, markers: bool = True,
                           bit_depth: int = 32) -> tuple[Path, Path, dict[str, Any]]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    audio, manifest = build_distortion_probe(params, cfg)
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
# alignment and coherent harmonic extraction
# ---------------------------------------------------------------------------

class Aligned:
    """A recording in probe time: integer-sample window access plus the clock scale.

    Only the integer part of the delay is used (the coherent analysis does not care
    about sub-sample shifts: phases are referenced to the fundamental). ``scale`` is
    cycles per recorded sample relative to nominal (1 / (1 + drift)).
    """

    def __init__(self, probe: np.ndarray, rec: np.ndarray, sr: int, delay_at, scale: float,
                 markers: Optional[dict[str, Any]]):
        self.probe, self.rec, self.sr = probe, rec, sr
        self.delay_at, self.scale, self.markers = delay_at, scale, markers

    def window(self, a: int, b: int) -> np.ndarray:
        d = int(round(self.delay_at(0.5 * (a + b))))
        out = np.zeros(b - a)
        lo, hi = max(a + d, 0), min(b + d, self.rec.size)
        if hi > lo:
            out[lo - (a + d):hi - (a + d)] = self.rec[lo:hi]
        return out


def align(probe_path: str | Path, recorded_path: str | Path,
          manifest: dict[str, Any], first_kind: str = "stair_step") -> Aligned:
    probe, sr = read_wav(probe_path)
    rec, rsr = read_wav(recorded_path)
    if sr != rsr:
        raise ValueError(f"sample rate mismatch: probe {sr} Hz, recording {rsr} Hz")
    r0 = rec[:, 0]
    n = min(probe.shape[0], int(manifest["duration"] * sr) + 1)
    mk = None
    if manifest.get("markers"):
        from .markers import find_markers
        mk = find_markers(rec, manifest, sr)
        if mk.get("found"):
            s_c = float(np.mean(manifest["markers"]["start"]["samples"]))
            e_c = float(np.mean(manifest["markers"]["end"]["samples"]))
            l0, l1 = float(mk["latency_start_samples"]), float(mk["latency_end_samples"])
            return Aligned(probe[:n, 0], r0, sr,
                           lambda p, s_c=s_c, e_c=e_c, l0=l0, l1=l1:
                           l0 + (l1 - l0) * (p - s_c) / (e_c - s_c),
                           1.0 / (1.0 + float(mk["drift_ppm"]) * 1e-6), mk)
    first = next(iter_segments(manifest, first_kind))
    al = estimate_delay(probe[:, 0], r0, sr, max_delay_s=2.0, search_s=6.0, start_s=first["start"])
    d = float(al.delay_samples)
    return Aligned(probe[:n, 0], r0, sr, lambda p, d=d: d, 1.0, mk)


def window_plan(f: float, sr: int, scale: float, win_s: float, nh: int = NH) -> tuple[int, int, int]:
    """(P, n, nh): periods in the window, window length in samples, harmonics available."""
    fs = f * scale
    p = max(1, int(math.floor(win_s * fs)))
    n = int(round(p * sr / fs))
    nh = max(1, min(nh, int(math.floor(0.49 * sr / f))))
    return p, n, nh


def _hann(n: int) -> np.ndarray:
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)


def coherent(x: np.ndarray, p: int, nh: int) -> dict[str, Any]:
    """Harmonics of x (n samples, p periods): complex c_k, k = 1..nh, THD+N."""
    n = x.size
    w = _hann(n)
    sw = float(np.sum(w))
    spec = np.fft.rfft(x * w)
    c = 2.0 * spec[p * np.arange(1, nh + 1)] / sw
    c1 = c[0]
    a1 = abs(c1)
    out: dict[str, Any] = {"c": c, "a1": float(a1)}
    if a1 < 1e-12:
        out.update(h=np.zeros(nh, dtype=complex), thdn_db=0.0, fund_db=-240.0)
        return out
    u = np.conj(c1) / a1
    k = np.arange(1, nh + 1)
    out["h"] = c * u ** k / a1
    fund = np.real(c1 * np.exp(2j * np.pi * p * np.arange(n) / n))
    res = x - float(np.mean(x)) - fund
    out["thdn_db"] = float(20.0 * math.log10(max(np.sqrt(np.mean(res ** 2)) / (a1 / math.sqrt(2.0)), 1e-12)))
    out["fund_db"] = float(20.0 * math.log10(a1 / math.sqrt(2.0)))
    return out


def silence_windows(manifest: dict[str, Any], sr: int, n: int,
                    kinds: tuple[str, ...] = ("carrier_gap", "tail", "lead_in", "gap"),
                    min_dur_s: float = 1.9, guard_s: float = 0.5, cap: int = 24) -> list[int]:
    starts: list[int] = []
    for s in manifest["segments"]:
        if s["kind"] not in kinds or s["duration"] < min_dur_s:
            continue
        a = int(round((s["start"] + guard_s) * sr))
        b = int(round((s["start"] + s["duration"] - guard_s) * sr))
        while a + n <= b and len(starts) < cap:
            starts.append(a)
            a += n
    return starts


def noise_floor(al: Aligned, manifest: dict[str, Any], p: int, n: int, nh: int
                ) -> Optional[dict[str, Any]]:
    """Per-harmonic noise amplitude (absolute, same estimator) from the silences.

    Power is the larger of the mean power at the exact harmonic bins (hum) and the mean
    power at bins 2..8 away on both sides (noise).
    """
    wins = silence_windows(manifest, al.sr, n)
    if not wins:
        return None
    w = _hann(n)
    sw = float(np.sum(w))
    ex = np.zeros(nh)
    off = np.zeros(nh)
    deltas = np.array([d for d in range(-8, 9) if abs(d) >= 2])
    for s in wins:
        spec = np.fft.rfft(al.window(s, s + n) * w)
        for k in range(1, nh + 1):
            m = p * k
            ex[k - 1] += (2.0 * abs(spec[m]) / sw) ** 2
            idx = m + deltas
            idx = idx[(idx > 0) & (idx < spec.size)]
            off[k - 1] += float(np.mean((2.0 * np.abs(spec[idx]) / sw) ** 2))
    ex /= len(wins)
    off /= len(wins)
    nk = np.sqrt(np.maximum(ex, off))
    return {"per_harmonic": nk, "rss": float(np.sqrt(np.sum(nk[1:] ** 2))), "windows": len(wins)}


# ---------------------------------------------------------------------------
# per-take analysis
# ---------------------------------------------------------------------------

def _cdb(a: float) -> float:
    return float(20.0 * math.log10(max(a, 1e-12)))


def analyze_take(al: Aligned, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Per carrier: steps with fundamental, gain, GR, complex harmonics, THD, THD+N, floor."""
    sr = al.sr
    win_s = float(manifest.get("config", {}).get("window_s", 1.0))
    carriers = []
    for ci, f in enumerate(manifest["config"]["carriers_hz"]):
        p, n, nh = window_plan(f, sr, al.scale, win_s)
        nz = noise_floor(al, manifest, p, n, nh)
        steps = []
        for s in manifest["segments"]:
            if s["kind"] != "stair_step" or s["carrier_index"] != ci:
                continue
            end = int(round((s["start"] + s["duration"] - SETTLE_GUARD_S) * sr))
            a, b = end - n, end
            r = coherent(al.window(a, b), p, nh)
            pr = coherent(al.probe[a:b], p, nh)
            h = r["h"]
            thd = float(np.sqrt(np.sum(np.abs(h[1:]) ** 2)))
            row = {
                "step": s["step_index"], "level_db": s["level_db"],
                "rel_threshold_db": s["rel_threshold_db"], "region": s["region"],
                "predicted_gr_db": s["predicted_gr_db"],
                "in_db": round(pr["fund_db"], 4), "fund_db": round(r["fund_db"], 4),
                "gain_db": round(r["fund_db"] - pr["fund_db"], 4),
                "thd_db": round(_cdb(thd), 2), "thdn_db": round(r["thdn_db"], 2),
                "h_re": [float(v.real) for v in h], "h_im": [float(v.imag) for v in h],
                "h_dbc": [round(_cdb(abs(v)), 2) for v in h],
                "h_phase_deg": [round(float(np.degrees(np.angle(v))), 1) for v in h],
            }
            if nz is not None:
                fl = nz["rss"] / max(r["a1"], 1e-12)
                row["floor_db"] = round(_cdb(fl), 2)
                row["noise_abs_rss"] = nz["rss"]
                row["noise_abs_h"] = [float(v) for v in nz["per_harmonic"]]
                row["a1"] = r["a1"]
                row["above_floor"] = bool(thd > FLOOR_FACTOR * fl)
            steps.append(row)
        steps.sort(key=lambda r: r["step"])
        g_low = float(np.mean([r["gain_db"] for r in steps[:3]]))
        for r in steps:
            r["gr_db"] = round(g_low - r["gain_db"], 3)
        carriers.append({"freq_hz": f, "periods": p, "window_samples": n, "harmonics": nh,
                         "rested_gain_db": round(g_low, 4),
                         "noise": None if nz is None else {
                             "windows": nz["windows"], "rss_dbfs": round(_cdb(nz["rss"]), 2),
                             "per_harmonic_dbfs": [round(_cdb(v), 2) for v in nz["per_harmonic"]]},
                         "steps": steps})
    return carriers


def _cplx(row: dict[str, Any]) -> np.ndarray:
    return np.asarray(row["h_re"]) + 1j * np.asarray(row["h_im"])


def _gr_result(d: np.ndarray, floor: Optional[float]) -> dict[str, Any]:
    """Summary of complex GR-element harmonics d (index k-1, H1 ignored)."""
    amp = np.abs(d)
    thd = float(np.sqrt(np.sum(amp[1:] ** 2)))
    out: dict[str, Any] = {
        "thd_db": round(_cdb(thd), 2),
        "h_dbc": [round(_cdb(float(a)), 2) for a in amp],
        "h_phase_deg": [round(float(np.degrees(np.angle(v))), 1) for v in d],
        "h_re": [float(v.real) for v in d], "h_im": [float(v.imag) for v in d],
    }
    out["h2_dbc"] = out["h_dbc"][1] if len(amp) > 1 else None
    out["h3_dbc"] = out["h_dbc"][2] if len(amp) > 2 else None
    if floor is not None:
        out["floor_db"] = round(_cdb(floor), 2)
        out["flagged"] = bool(thd < FLOOR_FACTOR * floor)
    return out


def method1(steps_in: list[dict[str, Any]], steps_by: list[dict[str, Any]], ref: str
            ) -> list[Optional[dict[str, Any]]]:
    """GR-element harmonics = compressed minus bypass (input- or output-level reference)."""
    by_lv = np.array([s["fund_db"] for s in steps_by])
    order = np.argsort(by_lv)
    hb = np.array([_cplx(s) for s in steps_by])
    out: list[Optional[dict[str, Any]]] = []
    for i, s in enumerate(steps_in):
        h_in = _cplx(s)
        floor = None
        have_noise = "floor_db" in s and "noise_abs_rss" in steps_by[i]
        if ref == "input":
            h_ref = hb[i]
            if have_noise:
                floor = math.hypot(10 ** (s["floor_db"] / 20.0),
                                   steps_by[i]["noise_abs_rss"] / max(steps_by[i]["a1"], 1e-12))
        else:
            lvl = s["fund_db"]
            if lvl < by_lv.min() - 0.5 or lvl > by_lv.max() + 0.5:   # np.interp clamps the rest
                out.append(None)
                continue
            xs = by_lv[order]
            h_ref = np.array([np.interp(lvl, xs, hb[order, k].real)
                              + 1j * np.interp(lvl, xs, hb[order, k].imag)
                              for k in range(hb.shape[1])])
            if have_noise:
                a_out = 10 ** (lvl / 20.0) * math.sqrt(2.0)
                floor = math.hypot(10 ** (s["floor_db"] / 20.0),
                                   steps_by[i]["noise_abs_rss"] / a_out)
        out.append(_gr_result(h_in - h_ref, floor))
    return out


def method2(steps: list[dict[str, Any]], below_rel_db: float = -4.0, n_fit: int = 6,
            gr_max_db: float = 0.5) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Single take: subtract the circuit term extrapolated in input level."""
    cand = [s for s in steps if s["rel_threshold_db"] <= below_rel_db]
    # sub-threshold: GR within gr_max_db of the last candidate's (the static curve may
    # carry a small pedestal, so the GR is compared with the candidate, not with zero)
    fit = [s for s in cand if cand and abs(s["gr_db"] - cand[-1]["gr_db"]) < gr_max_db][-n_fit:]
    info: dict[str, Any] = {"fit_steps": [s["step"] for s in fit], "power_law": "k-1"}
    if len(fit) < 3:
        info["error"] = "fewer than 3 sub-threshold steps"
        return [], info
    lref = fit[-1]["level_db"]
    nh = len(fit[0]["h_re"])
    ks = np.arange(1, nh + 1)

    def gains(level: float) -> np.ndarray:
        return 10.0 ** ((ks - 1) * (level - lref) / 20.0)

    g = np.array([gains(s["level_db"]) for s in fit])
    h = np.array([_cplx(s) for s in fit])
    have_noise = all("noise_abs_h" in s for s in fit)
    if have_noise:
        # weighted least squares: a step's weight is 1 / (relative noise of that harmonic)^2
        rel = np.maximum(np.array([np.asarray(s["noise_abs_h"]) / max(s["a1"], 1e-12) for s in fit]), 1e-12)
        wt = 1.0 / rel ** 2
    else:
        rel = np.full_like(g, 1e-6)
        wt = np.ones_like(g)
    den = np.sum(wt * g * g, axis=0)
    h0 = np.sum(wt * g * h, axis=0) / den
    sigma = 1.0 / np.sqrt(den)
    # chi2 of the level^(k-1) law on the fit steps (noise_abs_h is the rms of |c|, so
    # each of the two components has variance rel^2 / 2); 2 (n - 1) degrees of freedom
    chi2 = np.sum(2.0 * np.abs(h - g * h0) ** 2 / rel ** 2, axis=0) / (2.0 * (len(fit) - 1))
    law_ok = chi2 < CHI2_MAX if have_noise else np.ones(nh, bool)
    sig = np.abs(h0) > 3.0 * sigma if have_noise else np.ones(nh, bool)
    sig[0] = False
    # per harmonic: "extrapolated" (law fits), "held" (law does not fit: the last measured
    # ABSOLUTE value, constant in level, so its relative value falls with the level), or
    # "none" (not above the noise: circuit term 0, an upper bound is reported separately)
    mode = np.where(~sig, "none", np.where(law_ok, "extrapolated", "held"))
    h_last = h[-1]
    a_last = max(fit[-1].get("a1", 10 ** (fit[-1]["level_db"] / 20.0)), 1e-12)
    info["harmonic_mode"] = [str(v) for v in mode]
    info["circuit_significant"] = [bool(v) for v in sig]
    info["law_chi2"] = [round(float(v), 2) for v in chi2]

    def a_ratio(s: dict[str, Any]) -> float:
        return a_last / max(s.get("a1", 10 ** (s["level_db"] / 20.0)), 1e-12)

    def circuit(st: dict[str, Any]) -> np.ndarray:
        return np.where(mode == "extrapolated", h0 * gains(st["level_db"]),
                        np.where(mode == "held", h_last * a_ratio(st), 0.0))

    def uncertainty(st: dict[str, Any]) -> np.ndarray:
        """1-sigma uncertainty of the circuit term per harmonic (relative amplitude)."""
        return np.where(mode == "extrapolated", sigma * gains(st["level_db"]),
                        np.where(mode == "held", rel[-1] * a_ratio(st), 0.0))

    c_fit = np.array([circuit(s) for s in fit])
    info["fit_rms_dbc"] = round(_cdb(float(np.sqrt(np.mean(np.abs(h - c_fit)[:, 1:] ** 2)))), 2)
    info["circuit_thd_at_ref_dbc"] = round(_cdb(float(np.sqrt(np.sum(np.abs(circuit(fit[-1])[1:]) ** 2)))), 2)
    out = []
    for st in steps:
        d = _cplx(st) - circuit(st)
        fl = None
        if "floor_db" in st:
            # step floor combined with the uncertainty of the subtracted circuit term
            ext = float(np.sqrt(np.sum(uncertainty(st)[1:] ** 2)))
            fl = math.hypot(10 ** (st["floor_db"] / 20.0), ext)
        res = _gr_result(d, fl)
        st["m2_upper_bound_db"] = None
        if have_noise:
            # not-significant harmonics: circuit term 0 above, but H2 / H3 could hide up to
            # 3 sigma of extrapolated circuit distortion; the bound is reported on its own
            add = np.zeros(nh)
            for k in (1, 2):
                if k < nh and mode[k] == "none":
                    add[k] = 3.0 * sigma[k] * gains(st["level_db"])[k]
            st["m2_upper_bound_db"] = round(_cdb(float(np.sqrt(np.sum((np.abs(d)[1:] + add[1:]) ** 2)))), 2)
        out.append(res)
    return out, info


def analyze_distortion(probe_path: str | Path, recorded_path: str | Path,
                       manifest_path: Optional[str | Path] = None,
                       bypass_path: Optional[str | Path] = None,
                       model: Optional[CompressorParams] = None) -> dict[str, Any]:
    mp = Path(manifest_path) if manifest_path else Path(probe_path).with_name("probe.json")
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    if manifest.get("probe_type") != "distortion":
        raise ValueError(f"{mp}: not a distortion probe manifest")
    al = align(probe_path, recorded_path, manifest)
    carriers = analyze_take(al, manifest)
    by_carriers = None
    al_by = None
    if bypass_path is not None:
        al_by = align(probe_path, bypass_path, manifest)
        by_carriers = analyze_take(al_by, manifest)
    sr = al.sr
    for ci, c in enumerate(carriers):
        if model is not None:
            pl = LevelPlanner(model, sr, c["freq_hz"], channels=1)
            g0 = pl.gr_at(c["steps"][0]["level_db"])
            for s in c["steps"]:
                s["model_gr_db"] = round(pl.gr_at(s["level_db"]) - g0, 3)
        c["m2"], c["m2_fit"] = method2(c["steps"])
        for s, m in zip(c["steps"], c["m2"]):
            s["m2"] = m
        if by_carriers is not None:
            bc = by_carriers[ci]
            gains = [s["gain_db"] for s in bc["steps"]]
            c["bypass"] = {
                "rested_gain_db": bc["rested_gain_db"],
                "gain_db_mean": round(float(np.mean(gains)), 3),
                "gain_db_min": round(float(min(gains)), 3), "gain_db_max": round(float(max(gains)), 3),
                "rested_gain_diff_db": round(c["rested_gain_db"] - bc["rested_gain_db"], 3),
                "noise": bc["noise"],
            }
            m_in = method1(c["steps"], bc["steps"], "input")
            m_out = method1(c["steps"], bc["steps"], "output")
            for s, bs, a, b in zip(c["steps"], bc["steps"], m_in, m_out):
                s["bypass"] = {k: bs[k] for k in ("fund_db", "gain_db", "thd_db", "thdn_db",
                                                  "h_dbc", "h_phase_deg", "h_re", "h_im")}
                s["m1_in"], s["m1_out"] = a, b
    return {
        "version": VERSION, "kind": "complens_distortion",
        "probe": str(probe_path), "recorded": str(recorded_path),
        "bypass": None if bypass_path is None else str(bypass_path),
        "sample_rate": sr, "markers": al.markers, "clock_scale": al.scale,
        "headline": {"method1": "m1_in (input-stage reference)", "method2": "m2"},
        "plan": manifest.get("plan"), "carriers": carriers,
    }


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def _v(r: Optional[dict[str, Any]], key: str) -> str:
    """A value of a method result; below-floor results show the floor with a '<'."""
    if r is None:
        return "-"
    if r.get("flagged"):
        return f"<{r['floor_db']:.0f}" if key == "thd_db" else "-"
    v = r.get(key)
    return "-" if v is None else f"{v:.1f}"


def distortion_report_md(res: dict[str, Any]) -> str:
    L = ["# Distortion during gain reduction", "",
         f"Probe: `{res['probe']}`  compressed take: `{res['recorded']}`  "
         f"bypass take: `{res['bypass']}`", ""]
    mk = res.get("markers")
    if mk and mk.get("found"):
        L.append(f"Markers: latency {mk['latency_start_samples']:.2f} / "
                 f"{mk['latency_end_samples']:.2f} samples, drift {mk['drift_ppm']:+.2f} ppm.")
    else:
        L.append("Markers: not used or not found (alignment by cross-correlation).")
    L += ["", "All levels in dB relative to the fundamental (dBc) unless noted. `<x` means "
              "the GR-element value is below the noise floor of the measurement (floor x dBc); "
              "it is not distortion. Headline method 1 = input-stage reference (`m1 in`); "
              "`m1 out` is the output-stage reference; the spread between them is the "
              "uncertainty from the assumption that the stage contributions are small and "
              "additive. Method 2 needs no bypass take.", ""]
    for c in res["carriers"]:
        orders = ", ".join(f"H{k}" for k in range(2, c["harmonics"] + 1))
        L += [f"## Carrier {c['freq_hz']:g} Hz", "",
              f"Window {c['window_samples']} samples ({c['periods']} periods). Harmonics analysed "
              f"(those below 0.49 x the sample rate): {orders}; THD is their rss. Noise floor "
              "(rss of the same harmonics): "
              + (f"{c['noise']['rss_dbfs']:.1f} dBFS from {c['noise']['windows']} silent windows"
                 if c.get("noise") else "not measured (no silence found)") + ".", ""]
        by = c.get("bypass")
        if by:
            L += [f"Bypass gain: mean {by['gain_db_mean']:+.2f} dB (min {by['gain_db_min']:+.2f}, "
                  f"max {by['gain_db_max']:+.2f}); rested gain compressed minus bypass "
                  f"{by['rested_gain_diff_db']:+.2f} dB"
                  + (" (CHECK: levels not aligned)" if abs(by["rested_gain_diff_db"]) > 0.5 else "") + ".", ""]
        m2f = c.get("m2_fit", {})
        if m2f.get("error"):
            L += [f"Method 2: {m2f['error']}.", ""]
        else:
            held = [f"H{k + 1}" for k, m in enumerate(m2f.get("harmonic_mode", [])) if m == "held"]
            extr = [f"H{k + 1}" for k, m in enumerate(m2f.get("harmonic_mode", [])) if m == "extrapolated"]
            L += [f"Method 2 harmonics extrapolated: {', '.join(extr) or 'none'}; held constant "
                  f"(not extrapolated, law does not fit): {', '.join(held) or 'none'}; others not "
                  "above the noise (circuit term 0; `m2_upper_bound_db` in distortion.json adds "
                  "3 sigma of extrapolated H2 / H3 circuit distortion to the GR-element value). "
                  "A held harmonic keeps its last absolute value, so its relative value falls with "
                  "the level.", ""]
            L += [f"Method 2 circuit term fitted on steps {m2f['fit_steps']} (fit residual "
                  f"{m2f['fit_rms_dbc']} dBc, circuit THD at the last fit step "
                  f"{m2f['circuit_thd_at_ref_dbc']} dBc; harmonics not 3 sigma above the noise "
                  "get circuit term 0, so their GR-element value is an upper bound).", ""]
        head = ["step", "in dBFS", "GR dB", "THD", "THD+N", "floor"]
        if by:
            head += ["bypass THD", "m1 in THD", "H2", "H3", "m1 out THD", "H2", "H3"]
        head += ["m2 THD", "H2", "H3"]
        L += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for s in c["steps"]:
            row = [f"{s['step']}{'*' if s['region'] == 'fine' else ''}", f"{s['level_db']:.1f}",
                   f"{s['gr_db']:.2f}", f"{s['thd_db']:.1f}" + ("" if s.get("above_floor", True) else "?"),
                   f"{s['thdn_db']:.1f}", f"{s['floor_db']:.0f}" if "floor_db" in s else "-"]
            if by:
                b = s.get("bypass")
                row.append("-" if b is None else f"{b['thd_db']:.1f}")
                for key in ("m1_in", "m1_out"):
                    m = s.get(key)
                    row += [_v(m, "thd_db"), _v(m, "h2_dbc"), _v(m, "h3_dbc")]
            m = s.get("m2")
            row += [_v(m, "thd_db"), _v(m, "h2_dbc"), _v(m, "h3_dbc")]
            L.append("| " + " | ".join(row) + " |")
        L += ["", "`*` = fine (1 dB) step. `THD` and `THD+N` are of the whole output; a `?` after "
                  "THD means it is below twice the noise floor.", ""]
    return "\n".join(L)


def save_distortion(res: dict[str, Any], out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jp, mp = out / "distortion.json", out / "distortion_report.md"
    jp.write_text(json.dumps(res, indent=2), encoding="utf-8")
    mp.write_text(distortion_report_md(res), encoding="utf-8")
    return jp, mp


# ---------------------------------------------------------------------------
# low-frequency ripple distortion versus release (main probe, sc_tone segments)
# ---------------------------------------------------------------------------

def distortion_vs_release(dirs: list[str | Path], sub: str = "01_main",
                          win_s: float = 0.5) -> dict[str, Any]:
    """THD of the main probe's sidechain test tones (40 Hz ... 10 kHz) per release setting.

    Each dir is a session folder holding ``<sub>/probe.wav, probe.json, recorded.wav``
    (settings.json gives the release). The tone's last 0.5 s (before the final 50 ms) is
    analysed with the coherent estimator; the floor comes from the 2 s gaps.
    """
    runs = []
    for d in dirs:
        d = Path(d)
        base = d / sub if (d / sub / "recorded.wav").exists() else d
        manifest = json.loads((base / "probe.json").read_text(encoding="utf-8"))
        al = align(base / "probe.wav", base / "recorded.wav", manifest, first_kind="sc_tone")
        rel_ms = None
        sj = base / "settings.json"
        if sj.exists():
            try:
                v = json.loads(sj.read_text(encoding="utf-8")).get("release_ms")
                rel_ms = float(v) if isinstance(v, (int, float)) else None
            except (ValueError, OSError):
                pass
        tones = []
        for s in iter_segments(manifest, "sc_tone"):
            f = float(s["freq_hz"])
            p, n, nh = window_plan(f, al.sr, al.scale, win_s)
            end = int(round((s["start"] + s["duration"] - SETTLE_GUARD_S) * al.sr))
            r = coherent(al.window(end - n, end), p, nh)
            thd = float(np.sqrt(np.sum(np.abs(r["h"][1:]) ** 2)))
            row = {"freq_hz": f, "level_db": s["level_db"], "fund_db": round(r["fund_db"], 2),
                   "thd_db": round(_cdb(thd), 2), "thdn_db": round(r["thdn_db"], 2),
                   "h2_dbc": round(_cdb(float(abs(r["h"][1]))), 2) if nh > 1 else None,
                   "h3_dbc": round(_cdb(float(abs(r["h"][2]))), 2) if nh > 2 else None,
                   "harmonics": nh}
            nz = noise_floor(al, manifest, p, n, nh)
            if nz is not None:
                fl = nz["rss"] / max(r["a1"], 1e-12)
                row["floor_db"] = round(_cdb(fl), 2)
                row["above_floor"] = bool(thd > FLOOR_FACTOR * fl)
            tones.append(row)
        tones.sort(key=lambda t: t["freq_hz"])
        runs.append({"dir": str(d), "label": d.name, "release_ms": rel_ms, "tones": tones})
    runs.sort(key=lambda r: (r["release_ms"] is None, r["release_ms"] or 0.0))
    return {"version": VERSION, "kind": "complens_distortion_vs_release", "window_s": win_s,
            "runs": runs}


def release_report_md(res: dict[str, Any]) -> str:
    runs = res["runs"]
    freqs = sorted({t["freq_hz"] for r in runs for t in r["tones"]})
    def _lab(r: dict[str, Any]) -> str:
        rm = r["release_ms"]
        return f"{r['label']} ({'?' if rm is None else format(rm / 1000.0, 'g') + ' s'})"

    head = ["tone Hz"] + [_lab(r) for r in runs]
    L = ["# Tone distortion versus release (main probe sidechain tones)", "",
         "THD dB (H2..H10 relative to the fundamental) of the settled end of each 0.75 s "
         "tone; `?` = below twice the noise floor (not distortion). Low-frequency tones "
         "show gain-ripple distortion, which falls as the release gets longer.", "",
         "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for f in freqs:
        row = [f"{f:g}"]
        for r in runs:
            t = next((t for t in r["tones"] if t["freq_hz"] == f), None)
            row.append("-" if t is None else
                       f"{t['thd_db']:.1f}" + ("" if t.get("above_floor", True) else "?"))
        L.append("| " + " | ".join(row) + " |")
    L += ["", "H2 / H3 dBc:", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for f in freqs:
        row = [f"{f:g}"]
        for r in runs:
            t = next((t for t in r["tones"] if t["freq_hz"] == f), None)
            row.append("-" if t is None else f"{t['h2_dbc']} / {t['h3_dbc']}")
        L.append("| " + " | ".join(row) + " |")
    L.append("")
    return "\n".join(L)


def save_release(res: dict[str, Any], out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jp, mp = out / "distortion_vs_release.json", out / "distortion_vs_release.md"
    jp.write_text(json.dumps(res, indent=2), encoding="utf-8")
    mp.write_text(release_report_md(res), encoding="utf-8")
    return jp, mp
