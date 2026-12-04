"""Detector frequency-response probe and its analysis (Revision 8).

Spec: docs/wizard-design.md, "Revision 8", Measurement. METHODOLOGY section 4 / 13 item 1.

Probe: a 1 kHz carrier at the level that gives about ``gr_db`` (8 dB) of gain reduction (GR),
level-modulated sinusoidally by +-``mod_db`` (1.5 dB, in dB, so the level modulation is a pure
sine in the detector's log domain) at log-spaced rates from 0.3 to 100 Hz (12 rates by default),
at least ``min_cycles`` (6) whole cycles per rate, the carrier held at the unmodulated level for
``settle_s`` between the rates. A quiet sub-threshold reference tone at the start gives the rested
gain. Layout: lead-in silence, reference tone, an initial settle at the carrier level, then per
rate: modulation (whole cycles), settle. About 80 s.

Analysis (``analyze_detector``):

* GR(t) = rested gain - (output envelope - input envelope), both envelopes by lock-in at the carrier
  (a Hann kernel of two carrier periods, which nulls the 2 f image);
* per rate, over whole cycles after the first (``SKIP_CYCLES``), a least-squares fit of
  sin / cos / constant / ramp to GR(t) and to the measured input level gives the complex amplitudes
  Z_GR and Z_L; the transfer is H = Z_GR / Z_L in dB/dB (sin reference: a lag has a negative phase).
  Low rates read the static slope (1 - 1/ratio on a linear curve); the roll-off and phase lag at
  higher rates are the detector and the gain smoothing;
* a first-order fit H(f) = H0 / (1 + j 2 pi f tau) (H0 real): ``tau_ms``, ``corner_hz``, H0 and the
  residual. This is a description, not a detector model: attack / release asymmetry and the detector
  type are told apart by ``fit_detector``.

``fit_detector(simulate, trace, candidates)`` picks, from a list of parameter dicts, the one whose
simulated transfer is closest to the measured one, and gives the improvement against the current
model. ``simulate(params) -> GR trace`` returns either a sample-rate GR trace (dB) in probe time or
a complex array with one transfer per rate (``transfer_from_gr`` makes one from the other).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

from .audio import write_wav
from .distortion_probe import Aligned, align
from .dynamics_probe import LevelPlanner
from .model import CompressorParams

KIND = "complens_probe"
PROBE_TYPE = "detector"
VERSION = 1

MAX_DURATION_S = 150.0
SKIP_CYCLES = 1                # whole cycles dropped at the start of each rate (onset transient)
MIN_USED_CYCLES = 3
GAIN_TOL_DB = 30.0             # presence gate: the reference tone's gain must be within +-this of unity
SNR_MIN_DB = 10.0              # presence gate: the tone must be this far above the floor of the silences
IMPROVE_MARGIN = 0.2           # fit_detector: the best candidate's error must be this much lower ...
IMPROVE_ABS = 0.01             # ... and at least this much lower (dB/dB rms) than the current model's
DEFAULT_RATES_HZ = tuple(float(v) for v in np.geomspace(0.3, 100.0, 12))


@dataclass
class DetectorConfig:
    sample_rate: int = 48000
    carrier_hz: float = 1000.0
    gr_db: float = 8.0
    mod_db: float = 1.5
    rates_hz: tuple[float, ...] = DEFAULT_RATES_HZ
    min_cycles: int = 6
    min_mod_s: float = 2.0           # a rate also lasts at least this long (whole cycles)
    settle_s: float = 1.5
    initial_settle_s: float = 6.0
    ref_s: float = 1.5
    ref_below_db: float = 20.0       # reference tone: sine RMS this far below the threshold level
    ramp_s: float = 0.02
    lead_in_s: float = 1.0
    tail_s: float = 1.0
    max_level_db: float = -4.0       # sine RMS at the crest of the modulation


def _amp(level_db: float) -> float:
    return 10.0 ** (level_db / 20.0) * math.sqrt(2.0)


def build_detector_probe(params: CompressorParams, cfg: Optional[DetectorConfig] = None,
                         markers: bool = False) -> tuple[np.ndarray, dict[str, Any]]:
    """(mono float array (n, 1), manifest). ``markers`` adds the alignment clicks."""
    cfg = cfg or DetectorConfig()
    sr = int(cfg.sample_rate)
    pl = LevelPlanner(params, sr, cfg.carrier_hz, channels=1)
    thr = pl.threshold_margin_db(0.0)
    gr_rest = pl.gr_at(thr - cfg.ref_below_db)
    l0, achieved = pl.level_for_depth(cfg.gr_db + gr_rest)
    warnings: list[str] = []
    if l0 + cfg.mod_db > cfg.max_level_db:
        warnings.append(f"carrier level {l0:.1f} dBFS plus the modulation exceeds {cfg.max_level_db:g} "
                        "dBFS; reduced")
        l0 = cfg.max_level_db - cfg.mod_db
        achieved = pl.gr_at(l0)
    elif achieved < cfg.gr_db + gr_rest - 1.0:
        warnings.append(f"only {achieved - gr_rest:.1f} dB of GR reachable (wanted {cfg.gr_db:g})")
    l_ref = round(thr - cfg.ref_below_db, 3)
    l0 = round(l0, 3)
    parts: list[np.ndarray] = []
    segs: list[dict[str, Any]] = []
    pos = [0]
    ph = [0]

    def add(x: np.ndarray, kind: str, level_db: Optional[float], **extra: Any) -> None:
        segs.append({"id": f"{kind}_{len(segs):03d}", "kind": kind, "start": round(pos[0] / sr, 9),
                     "duration": round(x.size / sr, 9), "level_db": level_db, **extra})
        parts.append(x)
        pos[0] += x.size

    def carrier(env: np.ndarray) -> np.ndarray:
        n = env.size
        t = (ph[0] + np.arange(n)) / sr
        ph[0] += n
        return np.sin(2.0 * np.pi * cfg.carrier_hz * t) * env

    ramp = max(2, int(round(cfg.ramp_s * sr)))
    w = 0.5 - 0.5 * np.cos(np.pi * np.arange(ramp) / ramp)

    def const(sec: float, kind: str, level: float, prev: float, **extra: Any) -> float:
        a = _amp(level)
        env = np.full(int(round(sec * sr)), a)
        env[:ramp] = prev + (a - prev) * w
        add(carrier(env), kind, level, freq_hz=cfg.carrier_hz, **extra)
        return a

    add(np.zeros(int(round(cfg.lead_in_s * sr))), "lead_in", None)
    prev = const(cfg.ref_s, "det_ref", l_ref, 0.0)
    prev = const(cfg.initial_settle_s, "det_settle", l0, prev, rate_hz=None)
    rates = [float(v) for v in cfg.rates_hz]
    for i, f in enumerate(rates):
        cycles = max(int(cfg.min_cycles), int(math.ceil(cfg.min_mod_s * f - 1e-9)))
        n = int(round(cycles * sr / f))
        t = np.arange(n) / sr
        mod = cfg.mod_db * np.sin(2.0 * np.pi * f * t)
        env = _amp(l0) * 10.0 ** (mod / 20.0)
        add(carrier(env), "det_mod", l0, freq_hz=cfg.carrier_hz, rate_hz=f, cycles=cycles,
            mod_db=cfg.mod_db, rate_index=i, waveform="am_db_sine")
        prev = const(cfg.settle_s, "det_settle", l0, _amp(l0), rate_hz=f)
    parts[-1] = parts[-1].copy()
    parts[-1][-ramp:] *= w[::-1]
    add(np.zeros(int(round(cfg.tail_s * sr))), "tail", None)
    audio = np.concatenate(parts)[:, None]
    manifest: dict[str, Any] = {
        "version": 1, "kind": KIND, "probe_type": PROBE_TYPE, "sample_rate": sr, "channels": 1,
        "duration": round(audio.shape[0] / sr, 6), "lead_in_s": cfg.lead_in_s, "segments": segs,
        "plan": {"threshold_db": params.threshold_db, "ratio": params.ratio,
                 "threshold_level_db": round(thr, 3), "carrier_level_db": l0, "ref_level_db": l_ref,
                 "predicted_gr_db": round(achieved - gr_rest, 3), "warnings": warnings},
        "config": {"carrier_hz": cfg.carrier_hz, "mod_db": cfg.mod_db, "rates_hz": rates,
                   "min_cycles": cfg.min_cycles, "settle_s": cfg.settle_s, "ramp_s": cfg.ramp_s,
                   "skip_cycles": SKIP_CYCLES},
        "detector": {"version": VERSION},
    }
    if markers:
        from .markers import add_markers
        audio, manifest = add_markers(audio, manifest, sr)
    manifest["peak_dbfs"] = round(20.0 * math.log10(max(float(np.max(np.abs(audio))), 1e-12)), 3)
    return audio, manifest


def write_detector_probe(out_dir: str | Path, params: CompressorParams,
                         cfg: Optional[DetectorConfig] = None, markers: bool = True,
                         bit_depth: int = 32) -> tuple[Path, Path, dict[str, Any]]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    audio, man = build_detector_probe(params, cfg, markers=markers)
    if man["duration"] > MAX_DURATION_S:
        raise ValueError(f"detector probe is {man['duration']:.1f} s, over {MAX_DURATION_S:g} s")
    wav, js = out / "probe.wav", out / "probe.json"
    write_wav(wav, audio, man["sample_rate"], bit_depth=bit_depth)
    js.write_text(json.dumps(man, indent=2), encoding="utf-8")
    return wav, js, man


# ---------------------------------------------------------------------------
# demodulation
# ---------------------------------------------------------------------------

def _kernel(fc: float, sr: int) -> np.ndarray:
    m = max(8, int(round(2.0 * sr / fc)))
    k = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(m) / m)
    return k / np.sum(k)


def envelope_db(x: np.ndarray, fc: float, sr: int) -> np.ndarray:
    """Carrier envelope (dB, amplitude) by lock-in; the first and last kernel length are edge."""
    n = np.arange(x.size)
    z = x * np.exp(-2j * np.pi * fc * n / sr)
    env = 2.0 * np.convolve(z, _kernel(fc, sr), mode="same")
    return 20.0 * np.log10(np.maximum(np.abs(env), 1e-12))


def _modulation_phasor(y: np.ndarray, t: np.ndarray, f: float) -> tuple[complex, float]:
    """Z of y = Re-style fit y ~ a sin + b cos + c + d t over whole cycles: (a + j b, residual rms)."""
    tn = t - t[0]
    x = np.stack([np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t), np.ones_like(t),
                  tn / max(tn[-1], 1e-9)], axis=1)
    coef = np.linalg.lstsq(x, y, rcond=None)[0]
    res = y - x @ coef
    return complex(coef[0], coef[1]), float(np.sqrt(np.mean(res ** 2)))


def _mod_segments(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    return [s for s in manifest["segments"] if s["kind"] == "det_mod"]


def _span(seg: dict[str, Any], sr: int, skip: int = SKIP_CYCLES) -> tuple[int, int, float]:
    """Sample range (a, b) of the analysed whole cycles of a modulation segment, and the start sample."""
    f = float(seg["rate_hz"])
    s0 = int(round(seg["start"] * sr))
    a = s0 + int(round(skip * sr / f))
    b = s0 + int(round(int(seg["cycles"]) * sr / f))
    return a, b, float(s0)


def transfer_from_gr(gr: np.ndarray, manifest: dict[str, Any], sample_rate: Optional[int] = None
                     ) -> np.ndarray:
    """Complex transfer per rate (GR modulation / ideal level modulation, dB/dB) from a sample-rate
    GR trace (dB) in probe time, e.g. a model render with ``record_gr``."""
    sr = int(sample_rate or manifest["sample_rate"])
    g = np.asarray(gr, dtype=np.float64)
    if g.ndim == 2:
        g = g[:, 0]
    out = []
    for seg in _mod_segments(manifest):
        f = float(seg["rate_hz"])
        a, b, s0 = _span(seg, sr)
        if int(seg["cycles"]) - SKIP_CYCLES < MIN_USED_CYCLES or b > g.size:
            out.append(complex("nan"))
            continue
        t = (np.arange(a, b) - s0) / sr
        z, _ = _modulation_phasor(g[a:b], t, f)
        out.append(z / float(seg["mod_db"]))
    return np.asarray(out, dtype=np.complex128)


# ---------------------------------------------------------------------------
# first-order description
# ---------------------------------------------------------------------------

def first_order_fit(rates: np.ndarray, h: np.ndarray) -> dict[str, Any]:
    """H(f) = H0 / (1 + j 2 pi f tau), H0 real: log-tau grid plus a golden-section refinement."""
    ok = np.isfinite(h)
    f, hv = np.asarray(rates)[ok], np.asarray(h)[ok]
    if f.size < 3:
        return {"h0": None, "tau_ms": None, "corner_hz": None, "rms_error": None}
    w = 2.0 * np.pi * f

    def solve(tau: float) -> tuple[float, float]:
        a = 1.0 / (1.0 + 1j * w * tau)
        h0 = float(np.real(np.sum(np.conj(a) * hv)) / np.sum(np.abs(a) ** 2))
        return float(np.sqrt(np.mean(np.abs(hv - h0 * a) ** 2))), h0

    taus = np.geomspace(1e-4, 20.0, 240)
    errs = [solve(t)[0] for t in taus]
    i = int(np.argmin(errs))
    lo, hi = math.log(taus[max(i - 1, 0)]), math.log(taus[min(i + 1, taus.size - 1)])
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = hi - gr * (hi - lo), lo + gr * (hi - lo)
    for _ in range(40):
        if solve(math.exp(c))[0] < solve(math.exp(d))[0]:
            hi = d
        else:
            lo = c
        c, d = hi - gr * (hi - lo), lo + gr * (hi - lo)
    tau = math.exp(0.5 * (lo + hi))
    e, h0 = solve(tau)
    return {"h0": h0, "tau_ms": tau * 1000.0, "corner_hz": 1.0 / (2.0 * math.pi * tau),
            "rms_error": e}


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------

def silence_floor_db(al: Aligned, manifest: dict[str, Any],
                     kinds: tuple[str, ...] = ("lead_in", "tail"), min_dur_s: float = 0.4,
                     guard_start_s: float = 0.2, guard_end_s: float = 0.05) -> Optional[float]:
    """Broadband rms (dBFS, mean removed) of the recording in the probe's silences (median over the
    lead-in and tail windows), or None when the probe has none long enough. Used by the SNR gates of
    the mono probes."""
    vals = []
    for sg in manifest["segments"]:
        if sg["kind"] not in kinds or sg["duration"] < min_dur_s:
            continue
        a = int(round((sg["start"] + guard_start_s) * al.sr))
        b = int(round((sg["start"] + sg["duration"] - guard_end_s) * al.sr))
        if b - a < int(0.2 * al.sr):
            continue
        x = al.window(a, b)
        vals.append(float(np.sqrt(np.mean((x - np.mean(x)) ** 2))))
    if not vals:
        return None
    return float(20.0 * math.log10(max(float(np.median(vals)), 1e-12)))


def tone_rms_db(x: np.ndarray) -> float:
    return float(20.0 * math.log10(max(float(np.sqrt(np.mean((x - np.mean(x)) ** 2))), 1e-12)))


def analyze_aligned(al: Aligned, manifest: dict[str, Any]) -> dict[str, Any]:
    sr = al.sr
    fc = float(manifest["config"]["carrier_hz"])
    fc_rec = fc * al.scale
    ref = next(s for s in manifest["segments"] if s["kind"] == "det_ref")
    pad = int(round(2.0 * sr / fc)) + 2

    def gain_series(a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
        """(output - input envelope dB, input envelope dB) for probe samples a..b."""
        rec = al.window(a - pad, b + pad)
        prb = np.zeros(b - a + 2 * pad)
        lo, hi = max(a - pad, 0), min(b + pad, al.probe.size)
        prb[lo - (a - pad):hi - (a - pad)] = al.probe[lo:hi]
        e_in = envelope_db(prb, fc, sr)[pad:-pad]
        e_out = envelope_db(rec, fc_rec, sr)[pad:-pad]
        return e_out - e_in, e_in

    r0 = int(round((ref["start"] + 0.3) * sr))
    r1 = int(round((ref["start"] + ref["duration"] - 0.1) * sr))
    gain_rest = float(np.mean(gain_series(r0, r1)[0]))
    if not math.isfinite(gain_rest) or abs(gain_rest) > GAIN_TOL_DB:
        # presence gate: the reference tone must come back within a tolerance of the played level
        why = (f"the recorded reference tone is {gain_rest:+.1f} dB relative to the probe "
               f"(allowed +-{GAIN_TOL_DB:g} dB): no signal in the recording")
        return {"version": VERSION, "kind": "complens_detector", "sample_rate": sr, "valid": False,
                "reasons": [why], "rested_gain_db": gain_rest if math.isfinite(gain_rest) else None,
                "rates": [], "first_order": {"h0": None, "tau_ms": None, "corner_hz": None,
                                             "rms_error": None},
                "markers": al.markers, "clock_scale": al.scale, "plan": manifest.get("plan")}
    floor = silence_floor_db(al, manifest)
    tone = tone_rms_db(al.window(r0, r1))
    if floor is not None and tone - floor < SNR_MIN_DB:
        why = (f"the recorded reference tone ({tone:.1f} dBFS) is only {tone - floor:.1f} dB above the "
               f"floor of the silences ({floor:.1f} dBFS; need {SNR_MIN_DB:g} dB): too noisy to measure")
        return {"version": VERSION, "kind": "complens_detector", "sample_rate": sr, "valid": False,
                "reasons": [why], "rested_gain_db": gain_rest, "tone_db": tone, "floor_db": floor,
                "rates": [], "first_order": {"h0": None, "tau_ms": None, "corner_hz": None,
                                             "rms_error": None},
                "markers": al.markers, "clock_scale": al.scale, "plan": manifest.get("plan")}
    rates = []
    for seg in _mod_segments(manifest):
        f = float(seg["rate_hz"])
        a, b, s0 = _span(seg, sr)
        row: dict[str, Any] = {"rate_hz": f, "cycles": int(seg["cycles"]),
                               "used_cycles": int(seg["cycles"]) - SKIP_CYCLES}
        if row["used_cycles"] < MIN_USED_CYCLES:
            row["valid"] = False
            rates.append(row)
            continue
        gain, e_in = gain_series(a, b)
        gr = gain_rest - gain
        t = (np.arange(a, b) - s0) / sr
        z_gr, res = _modulation_phasor(gr, t, f)
        z_l, _ = _modulation_phasor(e_in, t, f)
        h = z_gr / z_l
        row.update(valid=True, h_re=float(h.real), h_im=float(h.imag), mag=float(abs(h)),
                   phase_deg=float(np.degrees(np.angle(h))),
                   level_mod_db=float(abs(z_l)), gr_mod_db=float(abs(z_gr)),
                   gr_mean_db=float(np.mean(gr)), residual_db=res,
                   snr=float(abs(z_gr) / max(res, 1e-12)))
        rates.append(row)
    good = [r for r in rates if r["valid"]]
    f = np.array([r["rate_hz"] for r in good])
    hv = np.array([complex(r["h_re"], r["h_im"]) for r in good])
    fo = first_order_fit(f, hv)
    return {"version": VERSION, "kind": "complens_detector", "sample_rate": sr, "valid": True,
            "rested_gain_db": gain_rest, "tone_db": tone, "floor_db": floor, "rates": rates,
            "first_order": fo,
            "markers": al.markers, "clock_scale": al.scale, "plan": manifest.get("plan")}


def analyze_detector(probe_path: str | Path, recorded_path: str | Path,
                     manifest_path: Optional[str | Path] = None) -> dict[str, Any]:
    mp = Path(manifest_path) if manifest_path else Path(probe_path).with_name("probe.json")
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    if manifest.get("probe_type") != PROBE_TYPE:
        raise ValueError(f"{mp}: not a detector probe manifest")
    al = align(probe_path, recorded_path, manifest, first_kind="det_ref")
    res = analyze_aligned(al, manifest)
    res["probe"], res["recorded"] = str(probe_path), str(recorded_path)
    return res


def save_detector(res: dict[str, Any], out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "detector.json"
    p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# fit
# ---------------------------------------------------------------------------

def default_candidates() -> list[dict[str, Any]]:
    """Peak detectors with several releases and RMS detectors with several windows."""
    c: list[dict[str, Any]] = [{"detector": "peak", "detector_release_ms": float(r)}
                               for r in (1.0, 5.0, 20.0, 50.0)]
    c += [{"detector": "rms", "rms_window_ms": float(w)} for w in (3.0, 10.0, 30.0, 100.0, 300.0)]
    return c


def _transfer_array(trace: Any) -> np.ndarray:
    if isinstance(trace, dict):
        return np.array([complex(r["h_re"], r["h_im"]) if r.get("valid") else complex("nan")
                         for r in trace["rates"]], dtype=np.complex128)
    return np.asarray(trace, dtype=np.complex128)


def transfer_error(h_sim: np.ndarray, h_meas: np.ndarray) -> dict[str, float]:
    ok = np.isfinite(h_sim) & np.isfinite(h_meas)
    if not np.any(ok):
        return {"error": float("inf"), "mag_err_db": float("inf"), "phase_err_deg": float("inf")}
    d = h_sim[ok] - h_meas[ok]
    mag = 20.0 * np.log10(np.maximum(np.abs(h_sim[ok]), 1e-6) / np.maximum(np.abs(h_meas[ok]), 1e-6))
    ph = np.degrees(np.angle(h_sim[ok] * np.conj(h_meas[ok])))
    return {"error": float(np.sqrt(np.mean(np.abs(d) ** 2))),
            "mag_err_db": float(np.sqrt(np.mean(mag ** 2))),
            "phase_err_deg": float(np.sqrt(np.mean(ph ** 2)))}


def fit_detector(simulate: Callable[[dict[str, Any]], Any], trace: Any,
                 candidates: Optional[Sequence[dict[str, Any]]] = None,
                 manifest: Optional[dict[str, Any]] = None,
                 current: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Pick the candidate detector whose simulated transfer is closest to the measured one.

    ``trace``: the ``analyze_detector`` result or a complex array (one transfer per rate).
    ``simulate(params)``: a sample-rate GR trace (needs ``manifest``) or a complex array.
    ``current``: the current model's params dict (default ``{}``, i.e. ``simulate({})``).
    The error is the rms of |H_sim - H_meas| over the rates (dB/dB). Returns ``best`` (params and
    error), ``current``, ``improvement`` (fraction of the current error) and ``improved``
    (improvement >= IMPROVE_MARGIN and the gain >= IMPROVE_ABS), ``candidates`` with errors."""
    if isinstance(trace, dict) and trace.get("valid") is False:
        raise ValueError("the detector analysis is invalid: " + "; ".join(trace.get("reasons", [])))
    meas = _transfer_array(trace)
    cands = list(candidates) if candidates is not None else default_candidates()

    def run(params: dict[str, Any]) -> dict[str, Any]:
        out = simulate(dict(params))
        arr = np.asarray(out)
        if arr.dtype.kind != "c" and arr.ndim >= 1 and arr.size != meas.size:
            if manifest is None:
                raise ValueError("simulate returned a GR trace: pass the probe manifest")
            arr = transfer_from_gr(arr, manifest)
        arr = np.asarray(arr, dtype=np.complex128).reshape(-1)
        if arr.size != meas.size:
            raise ValueError(f"simulate returned {arr.size} transfers, expected {meas.size}")
        return {"params": dict(params), **transfer_error(arr, meas)}

    cur = run(current if current is not None else {})
    rows = [run(p) for p in cands]
    best = min(rows, key=lambda r: r["error"]) if rows else cur
    if cur["error"] < best["error"]:
        best = cur
    gain = cur["error"] - best["error"]
    improvement = float(gain / cur["error"]) if cur["error"] > 0 and math.isfinite(cur["error"]) else 0.0
    return {"best": best, "current": cur, "improvement": improvement,
            "improved": bool(improvement >= IMPROVE_MARGIN and gain >= IMPROVE_ABS),
            "criteria": {"improve_margin": IMPROVE_MARGIN, "improve_abs": IMPROVE_ABS},
            "candidates": rows}
