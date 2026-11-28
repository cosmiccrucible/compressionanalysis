"""Alignment markers: short clicks at the start and end of a hardware probe file.

Purpose: when a probe is played out of an interface, through a unit and recorded
back, the recorded file has an unknown latency and the playback and record
clocks may differ by a few tens of ppm. Two click pairs, one before and one
after the probe content, let the analyser measure the latency at both ends and
therefore the clock drift, without touching the probe content.

Click shape: a 1 ms Hann-windowed 4 kHz cosine burst (49 samples at 48 kHz),
peak -30 dBFS (below the threshold of a typically set compressor, so it
leaves no gain reduction), identical on all channels. Why this and not a bare impulse:

* it has no meaningful DC content (an impulse is mostly DC/LF energy), so it
  survives AC-coupled inputs, output transformers and DC-blocking filters with
  its shape intact;
* its energy sits at 2-6 kHz, inside the passband of any audio chain, and the
  Hann window keeps it free of spectral splatter and of hard edges;
* it is short and low in energy (about -45 dB re a full-scale second), so it
  cannot leave gain reduction or memory in a compressor;
* the cosine is symmetric about the centre sample, so the matched-filter peak
  is the click centre, and the shape correlates the same with either polarity.

Layout (``add_markers``)::

    0.5 s silence | click | 40 ms | click | 5 s silence | PROBE | 1 s silence
    | click | 60 ms | click | 0.5 s silence

Silence lengths are measured from the click centre. The different spacings (40
ms start, 60 ms end) make the two patterns unambiguous.

Positions are exact sample indices of the click centres, stored in the manifest
``markers`` block. ``find_markers`` returns recorded positions with sub-sample
resolution (parabolic peak interpolation on the matched-filter envelope).
"""

from __future__ import annotations

import copy
import math
from typing import Any, Optional

import numpy as np

VERSION = 1
CLICK_FREQ_HZ = 4000.0
CLICK_DURATION_S = 0.001
CLICK_PEAK_DB = -30.0
START_LEAD_S = 0.5
START_SPACING_S = 0.040
SETTLE_S = 5.0          # silence between the start clicks and the content
END_SETTLE_S = 1.0      # silence between the content (which ends on its own tail) and the end clicks
DRIFT_WARN_MS = 1.0     # warn when clock drift moves the end of the file by more than this
END_SPACING_S = 0.060
END_TRAIL_S = 0.5

SEARCH_S = 2.0
START_SEARCH_S = 4.0    # the first 5.5 s of a marked file is silence + clicks, so a wider
                        # start search is safe (recordings started up to ~3.5 s early)
BAND_HZ = (1500.0, 8000.0)  # zero-phase band-pass before matching: hum and LF noise
                            # would otherwise dilute the normalised correlation
# Normalised correlation (0..1) below which a click pair counts as absent, and
# below which the result is reported as low confidence.
MISSING_NCC = 0.5
MIN_SNR_DB = 10.0       # click window energy over the median window energy of the search
LOW_NCC = 0.8
# Allowed deviation of the recorded click spacing from the nominal one.
SPACING_TOL_SAMPLES = 3


def click_template(sample_rate: int, freq_hz: float = CLICK_FREQ_HZ,
                   duration_s: float = CLICK_DURATION_S,
                   peak_db: float = CLICK_PEAK_DB) -> np.ndarray:
    """The click: odd length, symmetric about the centre sample, peak = peak_db."""
    n = max(5, int(round(duration_s * sample_rate)))
    if n % 2 == 0:
        n += 1
    k = np.arange(n) - (n - 1) // 2
    win = np.hanning(n + 2)[1:-1]
    x = np.cos(2.0 * np.pi * freq_hz * k / sample_rate) * win
    return x * (10.0 ** (peak_db / 20.0) / float(np.max(np.abs(x))))


def _samples(seconds: float, sample_rate: int) -> int:
    return int(round(seconds * sample_rate))


def marker_layout(content_samples: int, sample_rate: int) -> dict[str, Any]:
    """Exact sample indices (click centres) for a given content length."""
    s0 = _samples(START_LEAD_S, sample_rate)
    s1 = s0 + _samples(START_SPACING_S, sample_rate)
    prefix = s1 + _samples(SETTLE_S, sample_rate)
    e0 = prefix + content_samples + _samples(END_SETTLE_S, sample_rate)
    e1 = e0 + _samples(END_SPACING_S, sample_rate)
    total = e1 + _samples(END_TRAIL_S, sample_rate)
    return {"start": [s0, s1], "end": [e0, e1], "prefix_samples": prefix,
            "content_samples": int(content_samples), "total_samples": total}


def add_markers(audio: np.ndarray, manifest: Optional[dict[str, Any]],
                sample_rate: int) -> tuple[np.ndarray, dict[str, Any]]:
    """Return (audio with markers, updated manifest).

    ``manifest`` may be None (a calibration tone, say): a minimal manifest with
    one ``content`` segment is created. Every existing segment start moves by
    the prefix; ``align_marker`` segments and a ``markers`` block are added.
    The input arrays are not modified.
    """
    x = np.asarray(audio)
    if x.ndim == 1:
        x = x[:, None]
    n, ch = x.shape
    if manifest is not None and "markers" in manifest:
        raise ValueError("manifest already has a markers block")
    lay = marker_layout(n, sample_rate)
    prefix, total = lay["prefix_samples"], lay["total_samples"]
    out = np.zeros((total, ch), dtype=x.dtype)
    out[prefix:prefix + n] = x
    tmpl = click_template(sample_rate).astype(x.dtype)
    half = (tmpl.size - 1) // 2
    for centre in lay["start"] + lay["end"]:
        out[centre - half:centre - half + tmpl.size, :] = tmpl[:, None]

    if manifest is None:
        man: dict[str, Any] = {
            "version": 1, "kind": "complens_calibration",
            "sample_rate": int(sample_rate), "channels": int(ch),
            "segments": [{"id": "content_000", "kind": "content", "start": 0.0,
                          "duration": round(n / sample_rate, 9), "level_db": None}],
        }
    else:
        man = copy.deepcopy(manifest)
    shift = prefix / sample_rate
    for seg in man.get("segments", []):
        seg["start"] = round(float(seg["start"]) + shift, 9)

    labels = (("start_a", lay["start"][0]), ("start_b", lay["start"][1]),
              ("end_a", lay["end"][0]), ("end_b", lay["end"][1]))
    markers_segs = []
    for label, centre in labels:
        markers_segs.append({
            "id": f"align_marker_{label}", "kind": "align_marker",
            "start": round((centre - half) / sample_rate, 9),
            "duration": round(tmpl.size / sample_rate, 9),
            "level_db": CLICK_PEAK_DB, "label": label, "center_sample": int(centre),
        })
    man["segments"] = markers_segs[:2] + man.get("segments", []) + markers_segs[2:]
    man["duration"] = round(total / sample_rate, 6)
    man["channels"] = int(ch)
    man["markers"] = {
        "version": VERSION,
        "sample_rate": int(sample_rate),
        "click": {"shape": "hann_windowed_cosine", "freq_hz": CLICK_FREQ_HZ,
                  "duration_s": CLICK_DURATION_S, "length_samples": int(tmpl.size),
                  "peak_db": CLICK_PEAK_DB},
        "start": {"samples": lay["start"], "spacing_s": START_SPACING_S,
                  "spacing_samples": lay["start"][1] - lay["start"][0]},
        "end": {"samples": lay["end"], "spacing_s": END_SPACING_S,
                "spacing_samples": lay["end"][1] - lay["end"][0]},
        "prefix_samples": prefix,
        "prefix_s": round(prefix / sample_rate, 9),
        "content_samples": n,
        "content_duration_s": round(n / sample_rate, 9),
        "settle_s": SETTLE_S,
        "end_settle_s": END_SETTLE_S,
    }
    return out, man


# ---------------------------------------------------------------------------
# detection
# ---------------------------------------------------------------------------

def _hilbert(x: np.ndarray) -> np.ndarray:
    """Hilbert transform (the imaginary part of the analytic signal)."""
    n = x.size
    nfft = 1 << int(math.ceil(math.log2(2 * n)))
    f = np.fft.fft(x, nfft)
    h = np.zeros(nfft)
    h[0] = 1.0
    h[1:nfft // 2] = 2.0
    h[nfft // 2] = 1.0
    return np.imag(np.fft.ifft(f * h))[:n]


def _ncc(window: np.ndarray, tmpl: np.ndarray) -> np.ndarray:
    """Normalised matched-filter output (0..1) of the template with every
    position of ``window``; index i corresponds to the template centre at
    window[i]. Positions where the template would stick out are 0.

    The filter is the analytic (quadrature) template, so the output is the
    smooth correlation envelope: it is blind to polarity and to the carrier
    phase of the click, and has a single peak instead of one lobe per carrier
    half-cycle (a compressor that reshapes the click would otherwise move a
    real-valued matched filter by half a carrier period)."""
    m = tmpl.size
    half = (m - 1) // 2
    n = window.size
    out = np.zeros(n, dtype=np.float64)
    if n < m:
        return out
    nfft = 1 << int(math.ceil(math.log2(n + m)))
    w = np.fft.rfft(window, nfft)
    c1 = np.fft.irfft(w * np.conj(np.fft.rfft(tmpl, nfft)), nfft)
    c2 = np.fft.irfft(w * np.conj(np.fft.rfft(_hilbert(tmpl), nfft)), nfft)
    # c[k] = sum_j window[k + j] * tmpl[j], the template starting at k
    valid = n - m + 1
    mag = np.hypot(c1[:valid], c2[:valid])
    cs = np.concatenate(([0.0], np.cumsum(window * window)))
    energy = cs[m:m + valid] - cs[:valid]
    tnorm = math.sqrt(float(np.dot(tmpl, tmpl)))
    denom = np.sqrt(np.maximum(energy, 0.0)) * tnorm
    # A window of (near) digital silence has no meaningful correlation.
    ok = denom > 1e-9
    r = np.zeros(valid)
    r[ok] = np.minimum(mag[ok] / denom[ok], 1.0)
    out[half:half + valid] = r
    return out


def _refine(mag: np.ndarray, i: int) -> float:
    """Sub-sample peak position by parabolic interpolation of three samples."""
    if 0 < i < mag.size - 1:
        y0, y1, y2 = mag[i - 1], mag[i], mag[i + 1]
        den = y0 - 2.0 * y1 + y2
        if abs(den) > 1e-15:
            return i + float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5))
    return float(i)


def _bandpass(x: np.ndarray, sample_rate: int) -> np.ndarray:
    """Zero-phase FFT band-pass (raised-cosine edges, one octave wide) around the
    click band. Zero phase keeps the click centre where it is."""
    n = x.size
    if n < 8:
        return x
    nfft = 1 << int(math.ceil(math.log2(n)))
    f = np.fft.rfftfreq(nfft, 1.0 / sample_rate)
    lo, hi = BAND_HZ
    g = np.zeros_like(f)
    up = (f >= lo / 2.0) & (f < lo)
    g[up] = 0.5 - 0.5 * np.cos(np.pi * (f[up] - lo / 2.0) / (lo / 2.0))
    g[(f >= lo) & (f <= hi)] = 1.0
    dn = (f > hi) & (f <= 2.0 * hi)
    g[dn] = 0.5 + 0.5 * np.cos(np.pi * (f[dn] - hi) / hi)
    return np.fft.irfft(np.fft.rfft(x, nfft) * g, nfft)[:n]


def _find_pair(sig: np.ndarray, tmpl: np.ndarray, lo: int, hi: int,
               spacing: int, sample_rate: int = 48000) -> Optional[dict[str, Any]]:
    """Best click pair (first centre in [lo, hi)) with the given spacing."""
    lo = max(0, lo)
    hi = min(sig.size, hi)
    pad = spacing + SPACING_TOL_SAMPLES + tmpl.size
    a, b = lo, min(sig.size, hi + pad)
    if b - a < tmpl.size + 2:
        return None
    win = _bandpass(sig[a:b], sample_rate)
    ncc = _ncc(win, tmpl)  # the click lies inside the band, so the template needs no filter
    tol = SPACING_TOL_SAMPLES
    n = ncc.size
    # partner score: best ncc within +-tol of (t + spacing)
    best_partner = np.zeros(n)
    for d in range(spacing - tol, spacing + tol + 1):
        if d < n:
            best_partner[:n - d] = np.maximum(best_partner[:n - d], ncc[d:])
    score = np.minimum(ncc, best_partner)
    limit = min(n, hi - a)
    if limit <= 0:
        return None
    t = int(np.argmax(score[:limit]))
    if score[t] <= 0.0:
        return None
    # partner position
    seg = ncc[t + spacing - tol:t + spacing + tol + 1]
    u = t + spacing - tol + int(np.argmax(seg))
    # Energy check: a click must stand clearly above the background of the
    # (band-passed) search window. Band-limited noise alone can correlate with
    # the 4 kHz burst, so the NCC by itself is not enough.
    m = tmpl.size
    half = (m - 1) // 2
    cs = np.concatenate(([0.0], np.cumsum(win * win)))
    e = cs[m:] - cs[:-m]                       # energy of each template-length window
    if e.size == 0:
        return None
    bg = float(np.median(e))
    def _e(i: int) -> float:
        k = min(max(i - half, 0), e.size - 1)
        return float(e[k])
    snr = [10.0 * math.log10(max(_e(t), 1e-30) / max(bg, 1e-30)),
           10.0 * math.log10(max(_e(u), 1e-30) / max(bg, 1e-30))]
    if bg > 0.0 and min(snr) < MIN_SNR_DB:
        return None
    pos_a = a + _refine(ncc, t)
    pos_b = a + _refine(ncc, u)
    return {"positions": [pos_a, pos_b], "ncc": [float(ncc[t]), float(ncc[u])],
            "snr_db": [round(x, 1) if bg > 0.0 else None for x in snr]}


def find_markers(recorded: np.ndarray, manifest: dict[str, Any], sample_rate: int,
                 channel: int = 0, search_s: float = SEARCH_S) -> dict[str, Any]:
    """Locate the markers in a recording and derive latency and clock drift.

    The start pair is searched within +-``search_s`` of its expected position,
    the end pair within +-``search_s`` of its expected position plus the start
    latency. Latency is the recorded click position minus the expected one
    (averaged over the pair). ``drift_ppm`` = (end latency - start latency) /
    span * 1e6: positive means the end of the recording lands later than the
    start predicts, i.e. the recording holds more samples than were played
    (the recording clock runs fast relative to the playback clock). To undo it,
    shrink the recording by drift_ppm.
    Raises ValueError if the manifest has no markers block; a missing marker is
    reported as ``found: False``, not raised.
    """
    mk = manifest.get("markers")
    if not mk:
        raise ValueError("manifest has no markers block")
    if int(mk.get("sample_rate", sample_rate)) != int(sample_rate):
        raise ValueError("markers sample rate does not match the audio")
    rec = np.asarray(recorded, dtype=np.float64)
    if rec.ndim == 2:
        if not 0 <= channel < rec.shape[1]:
            raise ValueError(f"channel {channel} not in the recording")
        rec = rec[:, channel]
    rec = np.ascontiguousarray(rec)
    tmpl = click_template(sample_rate, float(mk["click"]["freq_hz"]),
                          float(mk["click"]["duration_s"]), float(mk["click"]["peak_db"]))
    sr = int(sample_rate)
    span = _samples(search_s, sr)
    warnings: list[str] = []

    def pattern(name: str, shift: float) -> Optional[dict[str, Any]]:
        exp = [int(v) for v in mk[name]["samples"]]
        spacing = int(mk[name]["spacing_samples"])
        centre = exp[0] + int(round(shift))
        w = _samples(max(search_s, START_SEARCH_S), sr) if name == "start" else span
        res = _find_pair(rec, tmpl, centre - w, centre + w, spacing, sr)
        if res is None or min(res["ncc"]) < MISSING_NCC:
            return None
        res["expected"] = exp
        res["latency_samples"] = float(np.mean(
            [p - e for p, e in zip(res["positions"], exp)]))
        res["spacing_samples"] = res["positions"][1] - res["positions"][0]
        return res

    out: dict[str, Any] = {"version": VERSION, "sample_rate": sr, "channel": channel,
                           "found": False, "start": None, "end": None,
                           "latency_start_samples": None, "latency_end_samples": None,
                           "latency_start_ms": None, "latency_end_ms": None,
                           "span_samples": None, "drift_ppm": None,
                           "drift_end_samples": None, "confidence": 0.0,
                           "warnings": warnings}
    st = pattern("start", 0.0)
    if st is None:
        warnings.append("start markers not found (missing or too weak)")
        return out
    en = pattern("end", st["latency_samples"])
    out["start"] = st
    out["latency_start_samples"] = round(st["latency_samples"], 4)
    out["latency_start_ms"] = round(st["latency_samples"] / sr * 1000.0, 4)
    if en is None:
        warnings.append("end markers not found (recording stopped early, or too weak)")
        out["confidence"] = round(min(st["ncc"]), 4)
        return out
    out["end"] = en
    out["found"] = True
    out["latency_end_samples"] = round(en["latency_samples"], 4)
    out["latency_end_ms"] = round(en["latency_samples"] / sr * 1000.0, 4)
    span_samples = float(np.mean(en["expected"]) - np.mean(st["expected"]))
    drift = (en["latency_samples"] - st["latency_samples"]) / span_samples * 1e6
    out["span_samples"] = span_samples
    out["drift_ppm"] = round(drift, 3)
    total = float(mk["prefix_samples"] + mk["content_samples"])
    out["drift_end_samples"] = round(drift * 1e-6 * total, 3)
    conf = min(min(st["ncc"]), min(en["ncc"]))
    out["confidence"] = round(float(conf), 4)
    if conf < LOW_NCC:
        warnings.append(f"marker confidence is low ({conf:.2f}); the click shape is distorted "
                        "or the recording is noisy")
    if abs(out["drift_end_samples"]) > DRIFT_WARN_MS * 1e-3 * sample_rate:
        warnings.append(
            f"clock drift {drift:+.1f} ppm moves the end of the file by "
            f"{out['drift_end_samples']:+.1f} samples; resample the recording "
            "(or the probe) before analysing the late segments")
    for label, r, nominal in (("start", st, mk["start"]["spacing_samples"]),
                              ("end", en, mk["end"]["spacing_samples"])):
        if abs(r["spacing_samples"] - nominal) > 1.0:
            warnings.append(f"{label} marker spacing {r['spacing_samples']:.1f} samples differs "
                            f"from the nominal {nominal}")
    return out
