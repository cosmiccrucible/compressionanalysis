"""Analogue Stereo: the component-tolerance L/R variant of a model (Revision 9).

A real stereo unit has two channels built from parts that are only equal within their
tolerance, so L and R do not compress exactly the same. ``make_offsets`` turns a part tolerance
``t`` (0 < t <= 0.05) and an integer seed into per-channel offsets of nine model terms (see
docs/wizard-design.md, "Revision 9"); ``apply_variant`` stores them in a model together with the
tolerance and the seed. The DSP (model.py, CompLensCore.h) reads only the stored offsets, so it
needs no random numbers.

Draws: ``numpy.random.default_rng(seed).standard_normal(18)``. z[0..16] are the parts p1..p17
of the table in the design document (in that order, so p5 is the opto gain-element part), each
mapped to a truncated normal deviation p = clip(z * t / 2, -t, t) (sigma t/2, clipped to +-t,
not redrawn, so the stream is fixed); z[17] is the VCA constant spread u = clip(z, -1, 1) scaled
by t / 0.05. All 18 are drawn for every model, also when a term does not use them, so the same
seed gives the same offsets on every model. The model only decides whether the gain-element
term uses the opto form (the default release behaviour is opto) or the VCA constant spread.

Each term has a difference D between channel L and channel R (dB for the level terms, a log
ratio for the scale terms). L gets +D/2 and R gets -D/2 (scale = exp(+-D/2)), so the geometric
mean of L and R is exactly the measured model.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np

from .model import (ANALOG_DB_TERMS, ANALOG_NEUTRAL, ANALOG_TERMS, CompressorParams,
                    behaviour_params)

MAX_TOLERANCE = 0.05
DB_PER_NEPER = 20.0 / math.log(10.0)          # 8.686 dB per neper (a resistor ratio error in dB)
N_DRAWS = 18                                   # 17 part draws + the VCA constant spread


def is_opto(model: CompressorParams) -> bool:
    """True when the model's default release behaviour is the opto mode (the gain element is an
    optical cell)."""
    return behaviour_params(model).release_mode == "opto"


def _check(tolerance: float, seed: Any) -> tuple[float, int]:
    t = float(tolerance)
    if not math.isfinite(t) or t < 0.0 or t > MAX_TOLERANCE * (1.0 + 1e-9):
        raise ValueError(f"tolerance must be in [0, {MAX_TOLERANCE}], got {tolerance!r}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or int(seed) < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    return t, int(seed)


def term_differences(model: CompressorParams, tolerance: float, seed: int) -> dict[str, float]:
    """D (L - R) of every term: dB for threshold_db and gain_db, the natural log of the L / R
    ratio for the scale terms. All zero for tolerance 0."""
    t, seed = _check(tolerance, seed)
    z = np.random.default_rng(seed).standard_normal(N_DRAWS)
    sigma = 0.5 * t
    p = [float(np.clip(sigma * v, -t, t)) for v in z[:17]]      # p[0] = p1 ... p[16] = p17
    u = float(np.clip(z[17], -1.0, 1.0)) * (t / MAX_TOLERANCE)
    opto = is_opto(model)
    k = 2.0 if opto else 1.0
    e = 2.0 * p[4] if opto else 0.008 * u
    return {
        "threshold_db": DB_PER_NEPER * (p[0] - p[1]),
        "gr_scale": (p[2] - p[3]) + e,
        "gain_db": 0.5 * DB_PER_NEPER * (p[5] - p[6]),
        "attack_scale": k * (p[7] + p[8]),
        "release_scale": k * (p[9] + p[10]),
        "detector_scale": p[11] + p[12],
        "gr_dist_scale": 4.0 * p[13],
        "drive_scale": 0.5 * (p[14] - p[15]),
        "hyst_scale": 2.0 * p[16],
    }


def make_offsets(model: CompressorParams, tolerance: float, seed: int) -> dict[str, dict[str, float]]:
    """{"L": {...}, "R": {...}} with the nine terms (ANALOG_TERMS). threshold_db and gain_db are
    offsets in dB (0 = none), the other terms are factors (1 = none). Deterministic per seed;
    tolerance 0 gives all 0 / 1."""
    d = term_differences(model, tolerance, seed)
    left: dict[str, float] = {}
    right: dict[str, float] = {}
    for term in ANALOG_TERMS:
        if term in ANALOG_DB_TERMS:
            left[term] = 0.5 * d[term]
            right[term] = 0.0 - 0.5 * d[term]
        else:
            left[term] = math.exp(0.5 * d[term])
            right[term] = math.exp(-0.5 * d[term])
    return {"L": left, "R": right}


def apply_variant(model: CompressorParams, tolerance: float, seed: int) -> CompressorParams:
    """A copy of ``model`` with analog_tolerance, analog_seed and analog_offsets set (analog_stereo,
    the switch default, is kept as it is). Tolerance 0 means no variant: the offsets are empty."""
    t, seed = _check(tolerance, seed)
    offsets = make_offsets(model, t, seed) if t > 0.0 else {}
    return dataclasses.replace(model, analog_tolerance=t, analog_seed=seed, analog_offsets=offsets)


def neutral_offsets() -> dict[str, dict[str, float]]:
    """The offsets of no tolerance (all 0 / 1)."""
    return {"L": dict(ANALOG_NEUTRAL), "R": dict(ANALOG_NEUTRAL)}
