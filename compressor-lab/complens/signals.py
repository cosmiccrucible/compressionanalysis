"""Measurement probe generation.

The probe is one deterministic WAV file containing every test segment. The
manifest records exact sample positions so analysis never has to guess what the
signal was doing. Process the probe through the compressor, keep the sample
rate unchanged, and pass the rendered file back to the analyser.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from .audio import db_to_lin, fade, normalize_rms, write_wav

# Highest sine step level, RMS dBFS: its peak is -1 dBFS.
MAX_SINE_RMS_DB = -4.0
# Noise segments are scaled down when their random peak would exceed this (-1 dBFS); the analysis
# measures the played signal, so only the nominal level in the manifest is then approximate.
PEAK_CEILING = 10.0 ** (-1.0 / 20.0)


def _peak_safe(*chans: np.ndarray) -> float:
    """Common gain (<= 1) that keeps every channel's peak at or below PEAK_CEILING."""
    peak = max(float(np.max(np.abs(c))) if c.size else 0.0 for c in chans)
    return min(1.0, PEAK_CEILING / peak) if peak > 0.0 else 1.0


@dataclass
class ProbeConfig:
    sample_rate: int = 48000
    channels: int = 2
    seed: int = 20261102
    lead_in_s: float = 1.0
    tail_s: float = 1.0
    static_step_s: float = 1.2
    static_gap_s: float = 0.3
    knee_step_s: float = 0.55
    knee_gap_s: float = 0.18
    burst_gap_s: float = 1.0
    release_tail_s: float = 3.0
    high_level_db: float = -6.0
    low_level_db: float = -42.0
    # Sine levels are RMS dBFS, so a sine peaks 3 dB higher: the sweeps stop at MAX_SINE_RMS_DB
    # (-1 dBFS peak). Above -3 dB RMS the WAV writer would hard-clip the steps (write_probe refuses).
    static_levels_db: tuple[float, ...] = tuple(float(x) for x in range(-60, -5, 3)) + (MAX_SINE_RMS_DB,)
    knee_levels_db: tuple[float, ...] = tuple(float(x) for x in range(-42, int(MAX_SINE_RMS_DB) + 1, 1))
    sc_freqs_hz: tuple[float, ...] = (40, 80, 160, 315, 630, 1250, 2500, 5000, 10000, 16000)
    sc_level_db: float = -9.0
    crest_level_db: float = -18.0
    dist_levels_db: tuple[float, ...] = tuple(float(x) for x in range(-54, -5, 6)) + (MAX_SINE_RMS_DB,)
    include_hysteresis_sweep: bool = True
    include_program_noise: bool = True
    slow_static: bool = False

    def apply_slow_static(self) -> None:
        # A slow staircase is needed when the release time is comparable to the
        # step length: an unsettled step makes the "static" curve a sequence of
        # partial release trajectories. The default probe is deliberately fast
        # enough for iteration; use slow_static for optical/vari-mu units and
        # for diagnosing tangled static/dynamic behaviour.
        self.slow_static = True
        self.static_step_s = max(self.static_step_s, 6.0)
        self.static_gap_s = max(self.static_gap_s, 2.0)
        self.knee_step_s = max(self.knee_step_s, 2.0)
        self.knee_gap_s = max(self.knee_gap_s, 1.0)

    def __post_init__(self) -> None:
        if self.slow_static:
            self.apply_slow_static()


def _tone(freq: float, n: int, sr: int, phase: float = 0.0) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / sr
    return np.sin(2.0 * np.pi * freq * t + phase)


def _triangle(freq: float, n: int, sr: int) -> np.ndarray:
    t = (np.arange(n, dtype=np.float64) / sr) * freq
    return 2.0 * np.abs(2.0 * (t - np.floor(t + 0.5))) - 1.0


def _square(freq: float, n: int, sr: int) -> np.ndarray:
    return np.sign(_tone(freq, n, sr))


def _two_tone(f1: float, f2: float, n: int, sr: int) -> np.ndarray:
    # Equal amplitude two-tone. Peak is ~6 dB above each component.
    return 0.5 * (_tone(f1, n, sr) + _tone(f2, n, sr, 0.37))


def _pinkish(n: int, rng: np.random.Generator) -> np.ndarray:
    """Cheap pink-ish noise by summing octave-spaced white sources."""
    out = np.zeros(n, dtype=np.float64)
    for octave in range(9):
        step = 2 ** octave
        m = (n + step - 1) // step
        white = rng.standard_normal(m)
        out += np.repeat(white, step)[:n] / math.sqrt(step)
    out -= np.mean(out)
    r = np.sqrt(np.mean(out * out))
    return out / max(r, 1e-12)


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """FFT-filtered pink noise with unit RMS."""
    white = rng.standard_normal(n)
    if n < 8:
        return white
    f = np.fft.rfftfreq(n, 1.0 / n)
    f[0] = 1.0
    X = np.fft.rfft(white) / np.sqrt(f)
    X[0] = 0.0
    x = np.fft.irfft(X, n)
    x -= np.mean(x)
    r = np.sqrt(np.mean(x * x))
    return x / max(r, 1e-12)


def _am_ramp_tone(freq: float, n: int, sr: int, db_start: float, db_end: float) -> np.ndarray:
    """Sine whose amplitude ramps linearly in dB from start to end."""
    t = np.arange(n, dtype=np.float64) / max(n - 1, 1)
    gain_db = db_start + (db_end - db_start) * t
    return np.sin(2.0 * np.pi * freq * np.arange(n) / sr) * db_to_lin(gain_db) * math.sqrt(2.0)


def _burst(freq: float, n: int, sr: int, level_db: float,
           fade_in_s: float = 0.0003, fade_out_s: float = 0.003) -> np.ndarray:
    # level_db is RMS dBFS for a sine, so peak amplitude is sqrt(2) higher.
    x = _tone(freq, n, sr) * db_to_lin(level_db) * math.sqrt(2.0)
    return fade(x, sr, fade_in_s, fade_out_s)


class ProbeBuilder:
    def __init__(self, config: ProbeConfig):
        self.cfg = config
        self.rng = np.random.default_rng(config.seed)
        self.parts: list[np.ndarray] = []
        self.segments: list[dict[str, Any]] = []
        self.pos = 0

    def _append(self, x: np.ndarray, kind: str, level_db: Optional[float],
                extra: Optional[dict[str, Any]] = None,
                label: Optional[str] = None) -> None:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = np.repeat(x[:, None], self.cfg.channels, axis=1)
        if x.shape[1] != self.cfg.channels:
            raise ValueError("segment channel mismatch")
        start = self.pos / self.cfg.sample_rate
        self.parts.append(x)
        seg = {
            "id": f"{kind}_{len(self.segments):03d}",
            "kind": kind,
            "start": round(start, 9),
            "duration": round(x.shape[0] / self.cfg.sample_rate, 9),
            "level_db": level_db,
        }
        if label:
            seg["label"] = label
        if extra:
            seg.update(extra)
        self.segments.append(seg)
        self.pos += x.shape[0]

    def silence(self, duration: float, kind: str = "gap") -> None:
        n = int(round(duration * self.cfg.sample_rate))
        if n > 0:
            self._append(np.zeros((n, self.cfg.channels)), kind, None)

    def add_stereo(self, left: np.ndarray, right: np.ndarray, kind: str,
                   level_db: Optional[float], extra: Optional[dict[str, Any]] = None) -> None:
        self._append(np.stack([left, right], axis=1), kind, level_db, extra)

    # -- individual test families ------------------------------------------------

    def sync(self) -> None:
        sr = self.cfg.sample_rate
        n = int(round(1.0 * sr))
        noise = _pink_noise(n, self.rng) * db_to_lin(-30.0)
        noise = fade(noise, sr, 0.01, 0.01)
        self._append(noise, "sync_noise", -30.0)
        self.silence(0.2)

    def level_reference(self) -> None:
        sr = self.cfg.sample_rate
        n = int(round(1.0 * sr))
        x = _burst(1000.0, n, sr, -20.0, 0.005, 0.01)
        self._append(x, "reference_tone", -20.0, {"freq_hz": 1000.0, "waveform": "sine"})
        self.silence(0.3)

    def static_staircase(self) -> None:
        sr = self.cfg.sample_rate
        levels = list(self.cfg.static_levels_db)
        order = levels + list(reversed(levels))
        direction = ["up"] * len(levels) + ["down"] * len(levels)
        for lvl, d in zip(order, direction):
            n = int(round(self.cfg.static_step_s * sr))
            x = _burst(1000.0, n, sr, lvl, 0.002, 0.01)
            self._append(x, "static_step", lvl,
                         {"freq_hz": 1000.0, "waveform": "sine", "direction": d})
            self.silence(self.cfg.static_gap_s)

    def knee_scan(self) -> None:
        sr = self.cfg.sample_rate
        for lvl in self.cfg.knee_levels_db:
            n = int(round(self.cfg.knee_step_s * sr))
            x = _burst(1000.0, n, sr, lvl, 0.002, 0.01)
            self._append(x, "knee_step", lvl,
                         {"freq_hz": 1000.0, "waveform": "sine"})
            self.silence(self.cfg.knee_gap_s)

    def crest_series(self) -> None:
        sr = self.cfg.sample_rate
        n = int(round(0.9 * sr))
        tests = [
            ("sine", _tone(1000.0, n, sr)),
            ("triangle", _triangle(1000.0, n, sr)),
            ("square", _square(1000.0, n, sr)),
            ("two_tone", _two_tone(1000.0, 1100.0, n, sr)),
            ("noise", _pink_noise(n, self.rng)),
        ]
        for name, x in tests:
            x = normalize_rms(x, self.cfg.crest_level_db)
            x = fade(x, sr, 0.005, 0.01)
            self._append(x, "crest", self.cfg.crest_level_db,
                         {"waveform": name, "rms_db": self.cfg.crest_level_db,
                          "freq_hz": 1000.0})
            self.silence(0.3)

    def attack_bursts(self) -> None:
        sr = self.cfg.sample_rate
        for dur_ms in (5, 20, 50, 100, 250, 500):
            n = int(round(dur_ms * 0.001 * sr))
            x = _burst(4000.0, n, sr, self.cfg.high_level_db, 0.0002, 0.002)
            self._append(x, "attack_burst", self.cfg.high_level_db,
                         {"duration_ms": dur_ms, "freq_hz": 4000.0})
            self.silence(self.cfg.burst_gap_s)

    def release_bursts(self) -> None:
        sr = self.cfg.sample_rate
        for dur_s in (0.05, 0.2, 1.0, 2.0):
            n = int(round(dur_s * sr))
            x = _burst(4000.0, n, sr, self.cfg.high_level_db, 0.0002, 0.003)
            self._append(x, "release_burst", self.cfg.high_level_db,
                         {"duration_ms": int(dur_s * 1000), "freq_hz": 4000.0})
            # A quiet carrier keeps the output measurable while the gain recovers.
            m = int(round(self.cfg.release_tail_s * sr))
            y = _tone(4000.0, m, sr) * db_to_lin(self.cfg.low_level_db) * math.sqrt(2.0)
            y = fade(y, sr, 0.001, 0.01)
            self._append(y, "release_tail", self.cfg.low_level_db,
                         {"freq_hz": 4000.0})
            self.silence(0.2)

    def sidechain_tones(self) -> None:
        sr = self.cfg.sample_rate
        n = int(round(0.75 * sr))
        for f in self.cfg.sc_freqs_hz:
            x = _tone(f, n, sr) * db_to_lin(self.cfg.sc_level_db) * math.sqrt(2.0)
            x = fade(x, sr, 0.01, 0.02)
            self._append(x, "sc_tone", self.cfg.sc_level_db,
                         {"freq_hz": f, "rms_db": self.cfg.sc_level_db})
            self.silence(0.25)

    def hysteresis_sweep(self) -> None:
        sr = self.cfg.sample_rate
        n = int(round(12.0 * sr))
        up = _am_ramp_tone(1000.0, n, sr, -50.0, -6.0)
        down = _am_ramp_tone(1000.0, n, sr, -6.0, -50.0)
        up = fade(up, sr, 0.05, 0.02)
        down = fade(down, sr, 0.02, 0.05)
        self._append(up, "hyst_sweep", -50.0,
                     {"freq_hz": 1000.0, "direction": "up", "end_level_db": -6.0})
        self._append(down, "hyst_sweep", -6.0,
                     {"freq_hz": 1000.0, "direction": "down", "end_level_db": -50.0})
        self.silence(0.3)

    def distortion_steps(self) -> None:
        sr = self.cfg.sample_rate
        n = int(round(0.75 * sr))
        for lvl in self.cfg.dist_levels_db:
            x = _burst(1000.0, n, sr, lvl, 0.005, 0.02)
            self._append(x, "dist_step", lvl, {"freq_hz": 1000.0})
            self.silence(0.2)
        # Two-tone tests for intermodulation.
        for f1, f2, lvl, tag in ((1000.0, 1100.0, -12.0, "low"),
                                 (19000.0, 20000.0, -8.0, "high")):
            x = _two_tone(f1, f2, n, sr)
            x = normalize_rms(x, lvl)
            x = fade(x, sr, 0.01, 0.02)
            self._append(x, "imd", lvl, {"f1_hz": f1, "f2_hz": f2, "tag": tag})
            self.silence(0.25)

    def stereo_tests(self) -> None:
        if self.cfg.channels < 2:
            # A mono probe has no stereo-linking test. The analyser reports
            # the stereo section as unavailable rather than guessing.
            return
        sr = self.cfg.sample_rate
        n = int(round(1.5 * sr))
        a = _burst(1000.0, n, sr, self.cfg.high_level_db, 0.002, 0.01)
        b = _burst(1000.0, n, sr, -30.0, 0.002, 0.01)
        self.add_stereo(a, b, "stereo_link", self.cfg.high_level_db,
                        {"left_db": self.cfg.high_level_db, "right_db": -30.0,
                         "freq_hz": 1000.0})
        self.silence(0.3)
        self.add_stereo(b, a, "stereo_link", -30.0,
                        {"left_db": -30.0, "right_db": self.cfg.high_level_db,
                         "freq_hz": 1000.0})
        self.silence(0.3)
        # Independent detectors are more likely to reveal themselves with
        # uncorrelated noise than with a common tone.
        nl = _pink_noise(n, self.rng) * db_to_lin(-12.0)
        nr = _pink_noise(n, self.rng) * db_to_lin(-30.0)
        g = _peak_safe(nl, nr)
        nl, nr = nl * g, nr * g
        self.add_stereo(fade(nl, sr, 0.01, 0.01), fade(nr, sr, 0.01, 0.01),
                        "stereo_noise", -12.0, {"left_db": -12.0, "right_db": -30.0})
        self.silence(0.3)

    def program_noise(self) -> None:
        sr = self.cfg.sample_rate
        n = int(round(3.0 * sr))
        x = _pink_noise(n, self.rng) * db_to_lin(-16.0)
        # Add pauses and transients so program dependent release is exercised.
        env = np.ones(n)
        env[: int(0.2 * sr)] = 0.05
        env[int(1.2 * sr): int(1.35 * sr)] = 0.02
        env[int(2.2 * sr): int(2.25 * sr)] = 1.8
        x = fade(x * env, sr, 0.005, 0.02)
        x = x * _peak_safe(x)
        self._append(x, "program_noise", -16.0, {"rms_db": -16.0})
        self.silence(0.4)

    # -- assembly ----------------------------------------------------------------

    def build(self) -> tuple[np.ndarray, dict[str, Any]]:
        self.silence(self.cfg.lead_in_s, "lead_in")
        self.sync()
        self.level_reference()
        self.static_staircase()
        self.knee_scan()
        self.crest_series()
        self.attack_bursts()
        self.release_bursts()
        self.sidechain_tones()
        if self.cfg.include_hysteresis_sweep:
            self.hysteresis_sweep()
        self.distortion_steps()
        self.stereo_tests()
        if self.cfg.include_program_noise:
            self.program_noise()
        self.silence(self.cfg.tail_s, "tail")

        audio = np.concatenate(self.parts, axis=0)
        manifest = {
            "version": 1,
            "kind": "complens_probe",
            "sample_rate": self.cfg.sample_rate,
            "channels": self.cfg.channels,
            "seed": self.cfg.seed,
            "duration": round(audio.shape[0] / self.cfg.sample_rate, 6),
            "lead_in_s": self.cfg.lead_in_s,
            "segments": self.segments,
            "config": {
                "static_step_s": self.cfg.static_step_s,
                "static_gap_s": self.cfg.static_gap_s,
                "knee_step_s": self.cfg.knee_step_s,
                "knee_gap_s": self.cfg.knee_gap_s,
                "high_level_db": self.cfg.high_level_db,
                "low_level_db": self.cfg.low_level_db,
                "slow_static": self.cfg.slow_static,
            },
        }
        return audio, manifest


def build_probe(config: Optional[ProbeConfig] = None) -> tuple[np.ndarray, dict[str, Any]]:
    return ProbeBuilder(config or ProbeConfig()).build()


def write_probe(out_dir: str | Path, config: Optional[ProbeConfig] = None,
                bit_depth: int = 32, markers: bool = False) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    audio, manifest = build_probe(config)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1.0 + 1e-6:
        raise ValueError(f"the probe peaks at {20.0 * np.log10(peak):+.2f} dBFS and would be clipped when "
                         f"written; keep sine levels at or below {MAX_SINE_RMS_DB:g} dB RMS")
    if markers:
        from .markers import add_markers
        audio, manifest = add_markers(audio, manifest, manifest["sample_rate"])
    wav_path = out / "probe.wav"
    json_path = out / "probe.json"
    write_wav(wav_path, audio, manifest["sample_rate"], bit_depth=bit_depth)
    json_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    template = {
        "threshold": None,
        "ratio": None,
        "attack_ms": None,
        "release_ms": None,
        "knee": None,
        "makeup_db": None,
        "detector": None,
        "topology": None,
        "sidechain_hpf_hz": None,
        "sidechain_lpf_hz": None,
        "stereo_link": None,
        "notes": "Fill in only what the front panel shows. Leave unknown values null or delete the key.",
    }
    (out / "settings.template.json").write_text(json.dumps(template, indent=2), encoding="utf-8")
    return wav_path, json_path


def iter_segments(manifest: dict[str, Any], kind: Optional[str] = None):
    for seg in manifest.get("segments", []):
        if kind is None or seg.get("kind") == kind:
            yield seg


def segment_slice(seg: dict[str, Any], sample_rate: int,
                  pad_start_s: float = 0.0, pad_end_s: float = 0.0) -> slice:
    a = int(round((seg["start"] + pad_start_s) * sample_rate))
    b = int(round((seg["start"] + seg["duration"] + pad_end_s) * sample_rate))
    return slice(max(0, a), max(0, b))
