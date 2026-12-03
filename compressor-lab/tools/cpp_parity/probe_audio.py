"""Probe excerpt used by the release-behaviour parity tests.

Generated with complens (48 kHz stereo): the release bursts (50 ms, 200 ms, 1 s, 2 s
with their tails) and the stereo programme noise of the wizard main probe, followed by a
slice of the dynamics probe (random level sequence). Deterministic (fixed seeds).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[2]
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

from complens.dynamics_probe import DynamicsConfig, build_dynamics_probe  # noqa: E402
from complens.signals import ProbeConfig, build_probe  # noqa: E402

SR = 48000


def _seg(manifest: dict, kind: str) -> list[dict]:
    return [s for s in manifest["segments"] if s["kind"] == kind]


def probe_excerpt(seconds: float = 40.0, sr: int = SR) -> np.ndarray:
    """(n, 2) float64 excerpt of about ``seconds`` (main probe bursts + dynamics random part)."""
    audio, man = build_probe(ProbeConfig(sample_rate=sr))
    bursts = _seg(man, "release_burst")
    t0 = bursts[0]["start"] - 1.0
    t1 = bursts[-1]["start"] + bursts[-1]["duration"] + 3.2
    parts = [audio[int(t0 * sr):int(t1 * sr)]]
    pn = _seg(man, "program_noise")[0]
    parts.append(audio[int(pn["start"] * sr):int((pn["start"] + pn["duration"] + 1.0) * sr)])
    have = sum(len(p) for p in parts) / sr
    if have < seconds:
        dyn, dm = build_dynamics_probe(DynamicsConfig.reduced_preset(sample_rate=sr))
        rs = _seg(dm, "random_seq")[0]
        a = int(rs["start"] * sr)
        parts.append(dyn[a:a + int((seconds - have) * sr)])
    out = np.concatenate(parts, axis=0)
    return out[:int(seconds * sr)]


if __name__ == "__main__":
    x = probe_excerpt()
    print(x.shape, x.shape[0] / SR, float(np.abs(x).max()))
