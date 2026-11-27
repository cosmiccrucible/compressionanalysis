"""Audio primitives used by the analyser.

Only numpy is required. WAV reading supports PCM 8/16/24/32 bit and IEEE
float 32/64 bit, including WAVE_FORMAT_EXTENSIBLE. All internal processing is
float64; files are written as 32 bit float by default.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

EPS = 1.0e-12


# ---------------------------------------------------------------------------
# level helpers
# ---------------------------------------------------------------------------

def db(x: np.ndarray | float) -> np.ndarray | float:
    """Amplitude to dB, with a floor instead of -inf."""
    return 20.0 * np.log10(np.maximum(np.abs(x), EPS))


def db_to_lin(x: np.ndarray | float) -> np.ndarray | float:
    return np.power(10.0, np.asarray(x) / 20.0)


def rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def rms_db(x: np.ndarray) -> float:
    return float(db(rms(x)))


def peak_db(x: np.ndarray) -> float:
    if x.size == 0:
        return -240.0
    return float(db(np.max(np.abs(x))))


def crest_db(x: np.ndarray) -> float:
    return peak_db(x) - rms_db(x)


def normalize_rms(x: np.ndarray, level_db: float) -> np.ndarray:
    r = rms(x)
    if r < EPS:
        return np.zeros_like(x)
    return x * (db_to_lin(level_db) / r)


# ---------------------------------------------------------------------------
# WAV I/O
# ---------------------------------------------------------------------------

@dataclass
class WavInfo:
    path: str
    sample_rate: int
    channels: int
    frames: int
    bit_depth: int
    format: str


def _decode_pcm(raw: bytes, bits: int) -> np.ndarray:
    if bits == 8:
        u = np.frombuffer(raw, dtype=np.uint8).astype(np.float64)
        return (u - 128.0) / 128.0
    if bits == 16:
        v = np.frombuffer(raw, dtype="<i2").astype(np.float64)
        return v / 32768.0
    if bits == 24:
        b = np.frombuffer(raw, dtype=np.uint8)
        if b.size % 3:
            b = b[: b.size - (b.size % 3)]
        b = b.reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v & 0x800000, v - 0x1000000, v)
        return v.astype(np.float64) / 8388608.0
    if bits == 32:
        v = np.frombuffer(raw, dtype="<i4").astype(np.float64)
        return v / 2147483648.0
    raise ValueError(f"unsupported PCM bit depth: {bits}")


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a RIFF/WAVE file into a (frames, channels) float64 array."""
    data = Path(path).read_bytes()
    if len(data) < 12 or data[0:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError(f"{path}: not a RIFF/WAVE file")

    pos = 12
    fmt: Optional[dict] = None
    payload: Optional[bytes] = None
    while pos + 8 <= len(data):
        cid = data[pos:pos + 4]
        size = struct.unpack("<I", data[pos + 4:pos + 8])[0]
        pos += 8
        chunk = data[pos:pos + size]
        pos += size + (size & 1)
        if cid == b"fmt ":
            if size < 16:
                raise ValueError(f"{path}: malformed fmt chunk")
            tag, channels, sr, _byte_rate, _align, bits = struct.unpack("<HHIIHH", chunk[:16])
            if tag == 0xFFFE:
                if size < 40:
                    raise ValueError(f"{path}: malformed extensible fmt chunk")
                tag = struct.unpack("<H", chunk[24:26])[0]
            fmt = {
                "tag": tag,
                "channels": channels,
                "sample_rate": sr,
                "bits": bits,
            }
        elif cid == b"data":
            payload = chunk
            if fmt is not None:
                break

    if fmt is None or payload is None:
        raise ValueError(f"{path}: missing fmt or data chunk")

    channels = int(fmt["channels"])
    bits = int(fmt["bits"])
    sr = int(fmt["sample_rate"])
    tag = int(fmt["tag"])
    if channels < 1:
        raise ValueError(f"{path}: invalid channel count")

    if tag == 3:
        if bits == 32:
            v = np.frombuffer(payload, dtype="<f4").astype(np.float64)
        elif bits == 64:
            v = np.frombuffer(payload, dtype="<f8").astype(np.float64)
        else:
            raise ValueError(f"{path}: unsupported float bit depth {bits}")
    elif tag == 1:
        v = _decode_pcm(payload, bits)
    else:
        raise ValueError(f"{path}: unsupported WAV format tag {tag} (compressed WAV is not supported)")

    frames = v.size // channels
    if frames == 0:
        return np.zeros((0, channels), dtype=np.float64), sr
    v = v[: frames * channels].reshape(frames, channels)
    return v, sr


def write_wav(path: str | Path, x: np.ndarray, sample_rate: int,
              bit_depth: int = 32) -> None:
    """Write a WAV file.

    bit_depth 32 writes IEEE float (format 3). 16 and 24 write PCM.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2:
        raise ValueError("x must be mono or (frames, channels)")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")

    channels = x.shape[1]
    if bit_depth == 32:
        tag = 3
        bits = 32
        payload = np.clip(x, -1.0, 1.0).astype("<f4").tobytes()
    elif bit_depth == 24:
        tag = 1
        bits = 24
        q = np.clip(x, -1.0, 1.0)
        v = np.round(q * 8388607.0).astype(np.int32).reshape(-1)
        b = np.empty((v.size, 3), dtype=np.uint8)
        u = v & 0xFFFFFF
        b[:, 0] = (u & 0xFF).astype(np.uint8)
        b[:, 1] = ((u >> 8) & 0xFF).astype(np.uint8)
        b[:, 2] = ((u >> 16) & 0xFF).astype(np.uint8)
        payload = b.tobytes()
    elif bit_depth == 16:
        tag = 1
        bits = 16
        payload = np.round(np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    else:
        raise ValueError("bit_depth must be 16, 24 or 32")

    block_align = channels * (bits // 8)
    byte_rate = sample_rate * block_align
    fmt = struct.pack("<HHIIHH", tag, channels, sample_rate, byte_rate, block_align, bits)
    chunks = b"fmt " + struct.pack("<I", len(fmt)) + fmt
    chunks += b"data" + struct.pack("<I", len(payload)) + payload
    if len(payload) & 1:
        chunks += b"\x00"
    riff = b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + chunks
    Path(path).write_bytes(riff)


def wav_info(path: str | Path) -> WavInfo:
    x, sr = read_wav(path)
    return WavInfo(str(path), sr, int(x.shape[1]), int(x.shape[0]),
                   32 if x.dtype == np.float64 else 0, "unknown")


# ---------------------------------------------------------------------------
# signal utilities
# ---------------------------------------------------------------------------

def next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (int(n) - 1).bit_length()


def hann(n: int) -> np.ndarray:
    if n <= 1:
        return np.ones(max(n, 0), dtype=np.float64)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / (n - 1))


def fade(x: np.ndarray, sample_rate: int, fade_in_s: float = 0.0,
         fade_out_s: float = 0.0) -> np.ndarray:
    y = np.array(x, dtype=np.float64, copy=True)
    n = y.shape[0]
    ni = min(int(round(fade_in_s * sample_rate)), n)
    no = min(int(round(fade_out_s * sample_rate)), n - ni)
    if ni > 1:
        w = 0.5 - 0.5 * np.cos(np.pi * np.arange(ni) / (ni - 1))
        if y.ndim == 2:
            y[:ni] *= w[:, None]
        else:
            y[:ni] *= w
    if no > 1:
        w = 0.5 + 0.5 * np.cos(np.pi * np.arange(no) / (no - 1))
        if y.ndim == 2:
            y[n - no:] *= w[:, None]
        else:
            y[n - no:] *= w
    return y


def analytic_envelope(x: np.ndarray) -> np.ndarray:
    """Hilbert amplitude envelope. x is mono."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    if n == 0:
        return np.zeros(0)
    nfft = next_pow2(n)
    X = np.fft.fft(x, nfft)
    h = np.zeros(nfft, dtype=np.float64)
    if nfft <= 2:
        h[:] = 1.0
    else:
        h[0] = 1.0
        h[1:nfft // 2] = 2.0
        if nfft % 2 == 0:
            h[nfft // 2] = 1.0
    y = np.fft.ifft(X * h)[:n]
    return np.abs(y)


def smooth(x: np.ndarray, window: int) -> np.ndarray:
    """Centred moving average with odd/even support and edge handling."""
    window = max(1, int(window))
    if window == 1:
        return np.asarray(x, dtype=np.float64)
    if window % 2 == 0:
        window += 1
    k = np.ones(window, dtype=np.float64) / window
    return np.convolve(np.asarray(x, dtype=np.float64), k, mode="same")


def short_time_rms(x: np.ndarray, window: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    window = max(1, int(window))
    p = np.convolve(x * x, np.ones(window) / window, mode="same")
    return np.sqrt(np.maximum(p, 0.0))


def crossfade_join(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    n = max(0, int(n))
    if n == 0 or a.size == 0 or b.size == 0:
        return np.concatenate([a, b])
    n = min(n, a.size, b.size)
    w = np.linspace(0.0, 1.0, n, endpoint=False)
    out = np.concatenate([a[:-n] if a.size > n else a[:0],
                          a[-n:] * (1.0 - w) + b[:n] * w,
                          b[n:]])
    return out


# ---------------------------------------------------------------------------
# alignment
# ---------------------------------------------------------------------------

@dataclass
class Alignment:
    delay_samples: float
    polarity: int
    confidence: float
    correlation: float


def estimate_delay(reference: np.ndarray, recorded: np.ndarray,
                   sample_rate: int, max_delay_s: float = 2.0,
                   search_s: float = 3.0, start_s: float = 0.0) -> Alignment:
    """Estimate the delay of `recorded` relative to `reference`.

    Uses FFT cross correlation of a bounded segment. Positive delay means the
    recorded signal is late (it must be advanced to align).
    """
    reference = np.asarray(reference, dtype=np.float64).reshape(-1)
    recorded = np.asarray(recorded, dtype=np.float64).reshape(-1)
    if reference.size == 0 or recorded.size == 0:
        return Alignment(0.0, 1, 0.0, 0.0)

    start = max(0, int(round(start_s * sample_rate)))
    n = min(int(round(search_s * sample_rate)), reference.size - start)
    if n < 16:
        start = 0
        n = min(reference.size, max(16, int(round(search_s * sample_rate))))
    n = min(n, reference.size)
    ref = reference[start:start + n]

    max_lag = int(round(max_delay_s * sample_rate))
    lo = max(0, start - max_lag)
    hi = min(recorded.size, start + n + max_lag)
    rec = recorded[lo:hi]
    if rec.size == 0:
        return Alignment(0.0, 1, 0.0, 0.0)

    # cross correlation: corr[k] = sum ref[i] * rec[i + lag]
    nfft = next_pow2(ref.size + rec.size)
    a = np.fft.rfft(ref, nfft)
    b = np.fft.rfft(rec, nfft)
    c = np.fft.irfft(b * np.conj(a), nfft)
    c = np.concatenate((c[-(ref.size - 1):], c[:rec.size]))
    lags = np.arange(-(ref.size - 1), rec.size)

    # lag is relative to `rec` start; convert to global delay
    allowed = (lags >= (start - lo) - max_lag) & (lags <= (start - lo) + max_lag)
    if not np.any(allowed):
        allowed = np.ones_like(lags, dtype=bool)
    idx_valid = np.flatnonzero(allowed)
    k = int(idx_valid[np.argmax(np.abs(c[idx_valid]))])
    peak = float(c[k])
    polarity = 1 if peak >= 0 else -1

    # parabolic interpolation
    frac = 0.0
    if 0 < k < c.size - 1:
        y0, y1, y2 = abs(c[k - 1]), abs(c[k]), abs(c[k + 1])
        den = y0 - 2.0 * y1 + y2
        if abs(den) > 1e-15:
            frac = 0.5 * (y0 - y2) / den
            frac = float(np.clip(frac, -0.5, 0.5))
    # lags[k] indexes `rec`, which starts at `lo`; ref starts at `start`.
    # Global delay = (lo + lags[k]) - start.
    lag = float(lags[k]) + frac - (start - lo)
    confidence = 0.0
    e_ref = float(np.dot(ref, ref))
    # Reconstruct the overlapping recorded segment for a stable normalisation.
    shift = int(round(lag + (start - lo)))
    if 0 <= shift < rec.size:
        seg = rec[shift:shift + ref.size]
        if seg.size == ref.size:
            e_rec = float(np.dot(seg, seg))
            if e_ref > EPS and e_rec > EPS:
                confidence = float(abs(np.dot(ref, seg)) / math.sqrt(e_ref * e_rec))
    return Alignment(lag, polarity, confidence, peak)


def shift_signal(x: np.ndarray, delay: float) -> np.ndarray:
    """Shift x by `delay` samples (positive moves right)."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if n == 0:
        return x.copy()
    d = float(delay)
    di = int(math.floor(d))
    frac = d - di
    if x.ndim == 2:
        out = np.zeros_like(x)
        for ch in range(x.shape[1]):
            out[:, ch] = shift_signal(x[:, ch], d)
        return out

    def integer_shift(sig: np.ndarray, k: int) -> np.ndarray:
        z = np.zeros_like(sig)
        if 0 <= k < n:
            z[k:] = sig[: n - k]
        elif -n < k < 0:
            z[: n + k] = sig[-k:]
        return z

    base = integer_shift(x, di)
    if frac == 0.0:
        return base
    # Linear interpolation between the floor and ceil integer shifts.
    upper = integer_shift(x, di + 1)
    return (1.0 - frac) * base + frac * upper


def align_pair(reference: np.ndarray, recorded: np.ndarray, sample_rate: int,
               max_delay_s: float = 2.0) -> tuple[np.ndarray, np.ndarray, Alignment]:
    """Advance recorded so it lines up with reference and match length.

    Returns (aligned_reference, aligned_recorded, alignment).
    """
    ref = np.asarray(reference, dtype=np.float64)
    rec = np.asarray(recorded, dtype=np.float64)
    if ref.ndim == 1:
        ref = ref[:, None]
    if rec.ndim == 1:
        rec = rec[:, None]
    channels = min(ref.shape[1], rec.shape[1])
    ref = ref[:, :channels]
    rec = rec[:, :channels]
    a = estimate_delay(ref[:, 0], rec[:, 0], sample_rate, max_delay_s=max_delay_s)
    rec = shift_signal(rec, -a.delay_samples)
    if a.polarity < 0:
        rec = -rec
    n = min(ref.shape[0], rec.shape[0])
    return ref[:n], rec[:n], a


# ---------------------------------------------------------------------------
# spectral helpers
# ---------------------------------------------------------------------------

def spectrum(x: np.ndarray, sample_rate: int, nfft: Optional[int] = None) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    n = x.size
    if n == 0:
        return np.zeros(0), np.zeros(0)
    if nfft is None:
        nfft = next_pow2(n)
    w = hann(n)
    X = np.fft.rfft(x * w, nfft)
    f = np.fft.rfftfreq(nfft, 1.0 / sample_rate)
    mag = np.abs(X) * 2.0 / max(np.sum(w), EPS)
    return f, mag


def tone_amplitude(x: np.ndarray, freq: float, sample_rate: int) -> float:
    """Amplitude of a sinusoid at a known frequency, Hann-windowed projection."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    n = x.size
    if n < 4 or freq <= 0:
        return 0.0
    t = np.arange(n, dtype=np.float64) / sample_rate
    w = hann(n)
    sw = np.sum(w)
    c = np.sum(x * w * np.cos(2.0 * np.pi * freq * t)) / max(sw, EPS)
    s = np.sum(x * w * np.sin(2.0 * np.pi * freq * t)) / max(sw, EPS)
    return float(2.0 * math.hypot(c, s))


def thd_db(x: np.ndarray, freq: float, sample_rate: int, harmonics: int = 10) -> float:
    """THD in dB relative to the fundamental."""
    f0 = tone_amplitude(x, freq, sample_rate)
    if f0 < EPS:
        return -240.0
    power = 0.0
    nyq = sample_rate * 0.5
    for h in range(2, harmonics + 1):
        fh = freq * h
        if fh >= nyq * 0.98:
            break
        a = tone_amplitude(x, fh, sample_rate)
        power += a * a
    return float(20.0 * math.log10(math.sqrt(power) / f0 + EPS))


def harmonic_amplitudes(x: np.ndarray, freq: float, sample_rate: int,
                        harmonics: int = 10) -> list[float]:
    out = []
    nyq = sample_rate * 0.5
    for h in range(1, harmonics + 1):
        fh = freq * h
        if fh >= nyq * 0.98:
            break
        out.append(tone_amplitude(x, fh, sample_rate))
    return out


def imd_db(x: np.ndarray, f1: float, f2: float, sample_rate: int) -> float:
    a1 = tone_amplitude(x, f1, sample_rate)
    a2 = tone_amplitude(x, f2, sample_rate)
    ref = math.sqrt(a1 * a1 + a2 * a2)
    if ref < EPS:
        return -240.0
    p = 0.0
    for f in (abs(2.0 * f1 - f2), abs(2.0 * f2 - f1)):
        if 0 < f < sample_rate * 0.49:
            a = tone_amplitude(x, f, sample_rate)
            p += a * a
    return float(20.0 * math.log10(math.sqrt(p) / ref + EPS))


def local_db_curve(x: np.ndarray, sample_rate: int, points: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Return octave-spaced frequency response magnitude in dB."""
    f, mag = spectrum(x, sample_rate)
    if f.size == 0:
        return np.zeros(0), np.zeros(0)
    freqs = np.geomspace(max(20.0, f[1]), min(sample_rate * 0.45, 20000.0), points)
    vals = np.interp(freqs, f, 20.0 * np.log10(np.maximum(mag, EPS)))
    return freqs, vals


# ---------------------------------------------------------------------------
# fitting helpers (small, dependency free)
# ---------------------------------------------------------------------------

def polyfit(x: np.ndarray, y: np.ndarray, degree: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size == 0:
        return np.zeros(degree + 1)
    A = np.vander(x, degree + 1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef


def interp_curve(x: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    return np.interp(x, xp, fp, left=fp[0], right=fp[-1])
