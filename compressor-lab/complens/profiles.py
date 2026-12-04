"""Control profiles for different compressor families.

A profile does not change the DSP engine. It changes which parameters are
exposed, their labels and their ranges. Hidden values stay at the fitted model
defaults, which is what you want for an LA-2A (no ratio knob) or a Fairchild
(time-constant switch).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .model import CompressorParams


@dataclass(frozen=True)
class ParamSpec:
    id: str
    label: str
    minimum: float
    maximum: float
    step: float
    field: str
    default: float
    choices: tuple[str, ...] = ()


# Exported "Stereo Link" parameter values (SNEX / C++ headers and the profiles): backward
# compatible with the older 0 max, 1 mean, 2 independent; sum is appended as 3. The runtime
# node (node_format.STEREO_LINK) has its own order 0 max, 1 mean, 2 sum, 3 independent.
EXPORT_STEREO_LINK = ("max", "mean", "independent", "sum")
GR_DISTORTION_ID = "GR Distortion"     # appended to every profile (0 off / 1 on)
ANALOGUE_STEREO_ID = "Analogue Stereo"  # appended last to every profile, after GR Distortion


def export_stereo_link(mode: str) -> int:
    """Exported Stereo Link value of a model's ``stereo_link`` (unknown = max, like the model)."""
    return EXPORT_STEREO_LINK.index(mode) if mode in EXPORT_STEREO_LINK else 0


def _v(p: CompressorParams, field: str) -> float:
    if field == "sc_hpf_hz":
        for f in p.sidechain_filters:
            if f.get("kind") == "highpass":
                return float(f.get("freq_hz", 20.0))
        return 20.0
    if field == "sc_lpf_hz":
        for f in p.sidechain_filters:
            if f.get("kind") == "lowpass":
                return float(f.get("freq_hz", 20000.0))
        return 20000.0
    if field == "output_drive":
        return float(p.output_drive) if p.output_stage in ("tanh", "table") else 0.0
    if field == "detector":
        return 0.0 if p.detector == "peak" else 1.0
    if field == "topology":
        return 0.0 if p.topology == "feedforward" else 1.0
    if field == "stereo_link":
        return float(export_stereo_link(p.stereo_link))
    value = getattr(p, field, 0.0)
    return float(value) if isinstance(value, (int, float)) else 0.0


def _spec(pid: str, label: str, lo: float, hi: float, step: float,
          field: str, p: CompressorParams,
          choices: tuple[str, ...] = ()) -> ParamSpec:
    return ParamSpec(pid, label, lo, hi, step, field, _v(p, field), choices)


def _gr_dist(p: CompressorParams) -> ParamSpec:
    """The runtime GR Distortion toggle (default: the model's gr_dist_enabled)."""
    return _spec(GR_DISTORTION_ID, "GR Distortion", 0.0, 1.0, 1.0, "gr_dist_enabled", p,
                 ("Off", "On"))


def _analog(p: CompressorParams) -> ParamSpec:
    """The runtime Analogue Stereo switch (default: the model's analog_stereo)."""
    return _spec(ANALOGUE_STEREO_ID, "Analogue Stereo", 0.0, 1.0, 1.0, "analog_stereo", p,
                 ("Off", "On"))


def clone(p: CompressorParams) -> list[ParamSpec]:
    return [
        _spec("Threshold", "Threshold", -60.0, 0.0, 0.1, "threshold_db", p),
        _spec("Ratio", "Ratio", 1.0, 40.0, 0.01, "ratio", p),
        _spec("Knee", "Knee", 0.0, 36.0, 0.1, "knee_db", p),
        _spec("Attack", "Attack", 0.01, 500.0, 0.01, "attack_ms", p),
        _spec("Release", "Release", 1.0, 10000.0, 0.1, "release_ms", p),
        _spec("Makeup", "Makeup", -36.0, 36.0, 0.1, "makeup_db", p),
        _spec("Mix", "Mix", 0.0, 1.0, 0.001, "mix", p),
        _spec("Detector", "Detector", 0.0, 1.0, 1.0, "detector", p),
        _spec("Topology", "Topology", 0.0, 1.0, 1.0, "topology", p),
        _spec("SC HPF", "Sidechain HPF", 20.0, 2000.0, 1.0, "sc_hpf_hz", p),
        _spec("SC LPF", "Sidechain LPF", 200.0, 20000.0, 1.0, "sc_lpf_hz", p),
        _spec("Stereo Link", "Stereo Link", 0.0, 3.0, 1.0, "stereo_link", p,
              ("Max", "Mean", "Independent", "Sum")),
        _spec("Output Drive", "Output Drive", 0.0, 12.0, 0.01, "output_drive", p),
        _gr_dist(p),
        _analog(p),
    ]


def la2a(p: CompressorParams) -> list[ParamSpec]:
    """Optical unit with no ratio/attack/release controls."""
    return [
        _spec("Input Drive", "Input Drive", -24.0, 24.0, 0.1, "input_gain_db", p),
        _spec("Peak Reduction", "Peak Reduction", -60.0, 0.0, 0.1, "threshold_db", p),
        _spec("Output Gain", "Output Gain", -24.0, 24.0, 0.1, "makeup_db", p),
        _gr_dist(p),
        _analog(p),
    ]


def fairchild(p: CompressorParams) -> list[ParamSpec]:
    """Vari-mu unit with a time-constant switch and stereo modes."""
    return [
        _spec("Input Drive", "Input Drive", -24.0, 24.0, 0.1, "input_gain_db", p),
        _spec("Threshold", "Threshold", -60.0, 0.0, 0.1, "threshold_db", p),
        _spec("Ratio", "Ratio", 1.0, 20.0, 0.01, "ratio", p),
        _spec("Attack", "Attack", 0.01, 100.0, 0.01, "attack_ms", p),
        _spec("Release", "Time Constant / Release", 1.0, 10000.0, 0.1, "release_ms", p),
        _spec("Output Gain", "Output Gain", -24.0, 24.0, 0.1, "makeup_db", p),
        _spec("Stereo Mode", "Stereo Mode", 0.0, 3.0, 1.0, "stereo_link", p,
              ("Linked", "Dual Mono", "Independent", "Sum")),
        _gr_dist(p),
        _analog(p),
    ]


def fet(p: CompressorParams) -> list[ParamSpec]:
    return [
        _spec("Input Drive", "Input Drive", -24.0, 24.0, 0.1, "input_gain_db", p),
        _spec("Threshold", "Threshold", -60.0, 0.0, 0.1, "threshold_db", p),
        _spec("Ratio", "Ratio", 1.0, 40.0, 0.01, "ratio", p),
        _spec("Attack", "Attack", 0.01, 100.0, 0.01, "attack_ms", p),
        _spec("Release", "Release", 1.0, 5000.0, 0.1, "release_ms", p),
        _spec("Output Gain", "Output Gain", -24.0, 24.0, 0.1, "makeup_db", p),
        _gr_dist(p),
        _analog(p),
    ]


def vca(p: CompressorParams) -> list[ParamSpec]:
    return [
        _spec("Threshold", "Threshold", -60.0, 0.0, 0.1, "threshold_db", p),
        _spec("Ratio", "Ratio", 1.0, 40.0, 0.01, "ratio", p),
        _spec("Knee", "Knee", 0.0, 36.0, 0.1, "knee_db", p),
        _spec("Attack", "Attack", 0.01, 500.0, 0.01, "attack_ms", p),
        _spec("Release", "Release", 1.0, 10000.0, 0.1, "release_ms", p),
        _spec("Makeup", "Makeup", -36.0, 36.0, 0.1, "makeup_db", p),
        _spec("Mix", "Mix", 0.0, 1.0, 0.001, "mix", p),
        _gr_dist(p),
        _analog(p),
    ]


PROFILES = {
    "clone": clone,
    "la2a": la2a,
    "fairchild": fairchild,
    "fet": fet,
    "vca": vca,
}


def get_profile(name: str, p: CompressorParams) -> list[ParamSpec]:
    if name not in PROFILES:
        raise ValueError(f"unknown profile: {name} (choose {', '.join(sorted(PROFILES))})")
    return PROFILES[name](p)


def profile_names() -> list[str]:
    return sorted(PROFILES)
