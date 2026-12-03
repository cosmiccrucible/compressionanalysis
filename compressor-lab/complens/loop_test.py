"""Loop test: a tone and a silence with alignment markers.

The user plays ``loop.wav`` out of the interface and records it back, through a
cable or through the hardware unit in hard bypass. ``analyze_loop`` measures
latency, clock drift, loop gain, noise floor and clipping headroom; the result
is the bypass reference for later capture steps.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .audio import write_wav
from .markers import add_markers, find_markers

TONE_HZ = 1000.0
RAMP_S = 0.010
MIDDLE_FRACTION = 0.8
CLIP_LEVEL = 0.999

GAIN_FAIL_DB = 20.0
GAIN_WARN_DB = 3.0
HEADROOM_WARN_DB = 6.0
NOISE_WARN_DB = -70.0
DRIFT_WARN_PPM = 50.0

_FLOOR = 1e-12


def _db(x: float) -> float:
    return 20.0 * math.log10(max(float(x), _FLOOR))


def _rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def build_loop_signal(sample_rate: int = 48000, level_db: float = -18.0,
                      tone_s: float = 5.0, silence_s: float = 3.0
                      ) -> tuple[np.ndarray, dict[str, Any]]:
    """1 kHz tone at ``level_db`` RMS dBFS (10 ms ramps), then silence, with markers."""
    sr = int(sample_rate)
    n_tone = int(round(tone_s * sr))
    n_sil = int(round(silence_s * sr))
    t = np.arange(n_tone) / sr
    amp = 10.0 ** (level_db / 20.0) * math.sqrt(2.0)
    tone = amp * np.sin(2.0 * np.pi * TONE_HZ * t)
    nr = min(int(round(RAMP_S * sr)), n_tone // 2)
    if nr > 0:
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(nr) / nr)
        tone[:nr] *= ramp
        tone[n_tone - nr:] *= ramp[::-1]
    content = np.concatenate([tone, np.zeros(n_sil)])[:, None].astype(np.float32)
    audio, man = add_markers(content, None, sr)
    prefix = man["markers"]["prefix_samples"]
    man["kind"] = "complens_loop_test"
    man["loop_test"] = {
        "tone_hz": TONE_HZ,
        "level_db_rms": float(level_db),
        "tone_start": round(prefix / sr, 9),
        "tone_duration": round(n_tone / sr, 9),
        "silence_start": round((prefix + n_tone) / sr, 9),
        "silence_duration": round(n_sil / sr, 9),
    }
    return audio.astype(np.float32), man


def write_loop_signal(out_dir, sample_rate: int = 48000, **kwargs) -> tuple[Path, Path]:
    """Write out_dir/loop.wav (32-bit float) and out_dir/loop.json."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    audio, man = build_loop_signal(sample_rate, **kwargs)
    wav = out / "loop.wav"
    js = out / "loop.json"
    write_wav(wav, audio, int(sample_rate), bit_depth=32)
    js.write_text(json.dumps(man, indent=2), encoding="utf-8")
    return wav, js


def _result(sr: int) -> dict[str, Any]:
    return {"version": 1, "sample_rate": int(sr), "latency_samples": None,
            "latency_ms": None, "drift_ppm": None, "marker_ncc": None,
            "played_rms_db": None, "recorded_rms_db": None, "loop_gain_db": None,
            "noise_floor_db": None, "peak_db": None, "headroom_db": None,
            "clipped": False, "snr_db": None, "verdict": "fail", "reasons": []}


def _mid(start_s: float, dur_s: float, sr: int) -> tuple[int, int]:
    a = int(round(start_s * sr))
    n = int(round(dur_s * sr))
    cut = int(round(n * (1.0 - MIDDLE_FRACTION) / 2.0))
    return a + cut, a + n - cut


def analyze_loop(played: np.ndarray, recorded: np.ndarray, manifest: dict[str, Any],
                 sample_rate: int, channel: int = 0) -> dict[str, Any]:
    """Measure a recording of the loop-test signal. See module docstring."""
    sr = int(sample_rate)
    res = _result(sr)
    reasons: list[str] = res["reasons"]
    lt = manifest.get("loop_test")
    if not lt:
        raise ValueError("manifest has no loop_test block")

    ply = np.asarray(played, dtype=np.float64)
    if ply.ndim == 2:
        ply = ply[:, 0]
    rec = np.asarray(recorded, dtype=np.float64)
    if rec.ndim == 1:
        rec = rec[:, None]
    if not 0 <= channel < rec.shape[1]:
        raise ValueError(f"channel {channel} not in the recording")
    rec = np.ascontiguousarray(rec[:, channel])

    # whole-take level facts (independent of the markers)
    peak = float(np.max(np.abs(rec))) if rec.size else 0.0
    res["peak_db"] = round(_db(peak), 3)
    res["headroom_db"] = round(-_db(peak), 3)
    res["clipped"] = bool(peak >= CLIP_LEVEL)

    m = find_markers(rec, manifest, sr, channel=0)
    if not m["found"]:
        reasons.append("markers not found; check the loop (level, routing, cable)")
        reasons.extend(str(w) for w in m.get("warnings", []) or [])
        if res["clipped"]:
            reasons.append("recording is clipped")
        return res
    lat_s = float(m["latency_start_samples"])
    lat_e = float(m["latency_end_samples"])
    res["latency_samples"] = int(round(lat_s))
    res["latency_ms"] = round(lat_s / sr * 1000.0, 4)
    res["drift_ppm"] = float(m["drift_ppm"])
    res["marker_ncc"] = float(m["confidence"])
    lat = int(round(0.5 * (lat_s + lat_e)))   # best single offset over the middle of the file

    def window(start_s: float, dur_s: float) -> tuple[np.ndarray, np.ndarray]:
        a, b = _mid(start_s, dur_s, sr)
        pa = ply[a:b]
        ra, rb = a + lat, b + lat
        out = np.zeros(pa.size)
        lo, hi = max(ra, 0), min(rb, rec.size)
        if hi > lo:
            out[lo - ra:hi - ra] = rec[lo:hi]
        return pa, out

    pt, rt = window(lt["tone_start"], lt["tone_duration"])
    _, rs = window(lt["silence_start"], lt["silence_duration"])
    played_rms = _db(_rms(pt))
    rec_rms = _db(_rms(rt))
    noise = _db(_rms(rs))
    res["played_rms_db"] = round(played_rms, 3)
    res["recorded_rms_db"] = round(rec_rms, 3)
    res["loop_gain_db"] = round(rec_rms - played_rms, 3)
    res["noise_floor_db"] = round(noise, 3)
    res["snr_db"] = round(rec_rms - noise, 3)

    gain = rec_rms - played_rms
    verdict = "ok"
    if res["clipped"]:
        verdict = "fail"
        reasons.append("recording is clipped (a sample reaches full scale); lower the input gain")
    if abs(gain) > GAIN_FAIL_DB:
        verdict = "fail"
        reasons.append(f"loop gain {gain:+.1f} dB is far from unity (limit {GAIN_FAIL_DB:g} dB); "
                       "check routing and gain staging")
    elif abs(gain) > GAIN_WARN_DB:
        if verdict == "ok":
            verdict = "warn"
        reasons.append(f"loop gain {gain:+.1f} dB: the loop is not unity (acceptable, noted)")
    if not res["clipped"] and res["headroom_db"] < HEADROOM_WARN_DB:
        if verdict == "ok":
            verdict = "warn"
        reasons.append(f"headroom {res['headroom_db']:.1f} dB is below {HEADROOM_WARN_DB:g} dB")
    if noise > NOISE_WARN_DB:
        if verdict == "ok":
            verdict = "warn"
        reasons.append(f"noise floor {noise:.1f} dBFS is above {NOISE_WARN_DB:g} dBFS")
    if abs(res["drift_ppm"]) > DRIFT_WARN_PPM:
        if verdict == "ok":
            verdict = "warn"
        reasons.append(f"clock drift {res['drift_ppm']:+.1f} ppm exceeds {DRIFT_WARN_PPM:g} ppm")
    res["verdict"] = verdict
    return res
