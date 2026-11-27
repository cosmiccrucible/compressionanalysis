"""Optional VST3 capture helper.

pedalboard is imported lazily so the core analyser keeps working without it.
On Windows, a .vst3 bundle can fail to scan but the inner
Contents/x86_64-win/*.vst3 binary usually loads. This module handles both.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .audio import write_wav


def plugin_binary(path: str | Path) -> Path:
    p = Path(path)
    if p.is_file():
        return p
    candidates = sorted(p.glob("Contents/*/*.vst3"))
    if not candidates:
        candidates = sorted(p.glob("Contents/*/*.dll"))
    if not candidates:
        raise FileNotFoundError(f"no loadable VST3 binary under {p}")
    # Prefer x86_64.
    for c in candidates:
        if "x86_64" in str(c).lower():
            return c
    return candidates[0]


def load_vst3(path: str | Path):
    try:
        from pedalboard import load_plugin
    except ImportError as e:  # pragma: no cover - optional dependency
        raise ImportError(
            "VST3 capture needs pedalboard. Install with: python -m pip install pedalboard"
        ) from e
    return load_plugin(str(plugin_binary(path)))


def describe_plugin(plugin) -> dict[str, Any]:
    params = {}
    for key, p in plugin.parameters.items():
        params[key] = {
            "name": p.name,
            "raw_value": p.raw_value,
            "min": p.min_value,
            "max": p.max_value,
            "step": p.step_size,
            "valid_values": list(p.valid_values) if p.valid_values else None,
        }
    return {"name": plugin.name, "parameters": params}


def _set_parameter(plugin, key: str, value: Any) -> None:
    if key not in plugin.parameters:
        raise KeyError(f"{plugin.name}: no parameter {key!r}")
    setattr(plugin, key, value)


def render_vst3(path: str | Path, audio: np.ndarray, sample_rate: int,
                parameters: Optional[dict[str, Any]] = None,
                chunk_size: int = 65536,
                buffer_size: int = 8192) -> tuple[np.ndarray, dict[str, Any]]:
    """Render a (frames, channels) array through a VST3.

    Returns (output, info). The plugin is reset exactly once, before the first
    sample. This matters: ``pedalboard.Plugin.__call__`` defaults to
    ``reset=True``, so calling the plugin once per chunk silently clears the
    compressor state at every chunk boundary. That produced a periodic gain
    release in the first validation set, which was mistaken for program-
    dependent behaviour. See docs/METHODOLOGY.md.
    """
    plugin = load_vst3(path)
    if parameters:
        for key, value in parameters.items():
            _set_parameter(plugin, key, value)
    plugin.reset()

    x = np.asarray(audio, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    frames, channels = x.shape
    out = np.zeros_like(x)
    for start in range(0, frames, chunk_size):
        block = x[start:start + chunk_size].T  # (channels, frames)
        # reset=False keeps the compressor state across our own chunks; the
        # plugin still receives buffer_size-sample blocks from pedalboard.
        y = plugin(block, sample_rate, buffer_size=buffer_size, reset=False)
        y = np.asarray(y)
        if y.ndim == 1:
            y = y[None, :]
        if y.shape[0] != channels:
            # Some plugins return mono for mono input; keep the first channel.
            y = np.repeat(y[:1], channels, axis=0)
        n = min(y.shape[1], block.shape[1])
        out[start:start + n] = y[:, :n].T
    info = {
        "plugin": plugin.name,
        "binary": str(plugin_binary(path)),
        "parameters": parameters or {},
        "latency_samples": getattr(plugin, "latency_samples", None),
    }
    return out.astype(np.float64), info


def write_capture(out_dir: str | Path, audio: np.ndarray, sample_rate: int,
                  processed: np.ndarray, info: dict[str, Any],
                  settings: dict[str, Any]) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    probe = out / "probe.wav"
    proc = out / "processed.wav"
    write_wav(probe, audio, sample_rate)
    write_wav(proc, processed, sample_rate)
    (out / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    (out / "plugin.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return {"probe": probe, "processed": proc}
