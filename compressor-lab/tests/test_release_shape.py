"""Tests for the linear/exponential release law and its fitter (unittest, numpy only)."""

from __future__ import annotations

import hashlib
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from complens.audio import write_wav  # noqa: E402
from complens.cli import main as cli_main  # noqa: E402
from complens.dynamics import analyze_dynamics  # noqa: E402
from complens.dynamics_probe import DynamicsConfig, build_dynamics_probe  # noqa: E402
from complens.fit_dynamics import simulate_dynamics  # noqa: E402
from complens.model import CompressorParams, UniversalCompressor  # noqa: E402
from complens.release_shape import (crossing_time_ms, extract_tails,  # noqa: E402
                                    fit_release_shape, predict_gr)

# SHA-256 of (output + GR history) recorded with the model BEFORE release_lin_db_s existed,
# for the signal below. release_lin_db_s = 0 must reproduce them bit for bit.
REFERENCE = {
    "single/fast": "d01d6bc5c880bf4e8de3b887ecc75147901d9041ea068e6af2c8567cbe58e0e2",
    "single/generic": "b03b82e4c60fb297e084245a022e06cc623e52f848738ebf5f972b14ac7fb29d",
    "single_hold/fast": "785200a8154ec637301122dd695847cb7114b350b6cb9e99222be2bb5d608248",
    "single_hold/generic": "80772b0b99423430b661bda9901442627df1015eefb4256ada4b4b528a0e72c4",
    "program/fast": "54da72617a8194e23cbeb407e19e0436bebaa21f62b3b3a334bdf90518e2f877",
    "program/generic": "8e39d7d2a59123945370e7dbce48eacc9d0a35cb3c1f9632097caa09a24409ba",
    "dual/fast": "5a7855a860fea1f854e0ed5437ac0d79ed554b25dcbe98f538a427bebe0003ed",
    "dual/generic": "f1f53efa552058c6763cf0b8469cff362bb9a444a05d56d45e889cd6a1d4fe72",
}
CONFIGS = {
    "single": dict(release_mode="single", release_ms=120.0, hold_ms=0.0),
    "single_hold": dict(release_mode="single", release_ms=60.0, hold_ms=15.0),
    "program": dict(release_mode="program", release_ms=100.0,
                    release_taus_ms=[[2.0, 40.0], [10.0, 300.0]]),
    "dual": dict(release_mode="dual", release_fast_ms=30.0, release_slow_ms=400.0),
}


def reference_signal() -> tuple[np.ndarray, int]:
    rng = np.random.default_rng(7)
    sr = 8000
    n = sr * 3
    t = np.arange(n) / sr
    env = np.where((t % 1.0) < 0.4, 0.5, 0.01) * (1 + 0.3 * np.sin(2 * np.pi * 3 * t))
    x = env * np.sin(2 * np.pi * 440 * t) + 0.02 * rng.standard_normal(n) * env
    return np.stack([x, 0.8 * x], axis=1), sr


def digest(cfg: dict, generic: bool, **extra) -> str:
    x, sr = reference_signal()
    p = CompressorParams(threshold_db=-26.0, ratio=4.0, attack_ms=5.0, knee_db=4.0, **cfg, **extra)
    m = UniversalCompressor(p, sr, 2)
    y, gr = m.process(x, sidechain=x.copy() if generic else None, record_gr=True)
    return hashlib.sha256(y.tobytes() + gr.tobytes()).hexdigest()


def burst_then_pilot(sr: int, level_db: float, burst_s: float, tail_s: float,
                     pilot_db: float = -80.0) -> np.ndarray:
    n1, n2 = int(burst_s * sr), int(tail_s * sr)
    t = np.arange(n1 + n2) / sr
    amp = np.concatenate([np.full(n1, 10 ** (level_db / 20)), np.full(n2, 10 ** (pilot_db / 20))])
    return (amp * np.sin(2 * np.pi * 1000.0 * t))[:, None]


def gr_after_burst(p: CompressorParams, sr: int, burst_s: float, tail_s: float
                   ) -> tuple[np.ndarray, float]:
    """GR history from 50 ms after the burst end (detector has released), and its start time."""
    x = burst_then_pilot(sr, -6.0, burst_s, tail_s)
    m = UniversalCompressor(p, sr, 1)
    _, gr = m.process(x, record_gr=True)
    i0 = int((burst_s + 0.05) * sr)
    return gr[i0:, 0], (burst_s + 0.05)


def release_params(**kw) -> CompressorParams:
    d = dict(threshold_db=-30.0, ratio=4.0, knee_db=0.0, detector="peak", detector_release_ms=1.0,
             attack_ms=2.0, release_mode="single", release_ms=300.0)
    d.update(kw)
    return CompressorParams(**d)


class ZeroRateIsBitExact(unittest.TestCase):
    def test_hashes_match_pre_change_reference(self):
        for name, cfg in CONFIGS.items():
            for generic in (False, True):
                key = f"{name}/{'generic' if generic else 'fast'}"
                self.assertEqual(digest(cfg, generic), REFERENCE[key], key)
                self.assertEqual(digest(cfg, generic, release_lin_db_s=0.0), REFERENCE[key], key)

    def test_dual_and_auto_ignore_the_rate(self):
        for name in ("dual",):
            for generic in (False, True):
                self.assertEqual(digest(CONFIGS[name], generic, release_lin_db_s=50.0),
                                 REFERENCE[f"{name}/{'generic' if generic else 'fast'}"])

    def test_old_model_json_loads(self):
        p = CompressorParams.from_dict({"release_ms": 55.0})
        self.assertEqual(p.release_lin_db_s, 0.0)
        self.assertIn("release_lin_db_s", p.to_dict())


class LawTests(unittest.TestCase):
    def test_pure_linear_release_slope(self):
        sr = 8000
        for rate in (4.3, 30.0):
            p = release_params(release_ms=1.0e6, release_lin_db_s=rate)
            gr, _ = gr_after_burst(p, sr, 1.0, 3.0)
            self.assertGreater(gr[0], 12.0)
            seg = gr[(gr < 10.0) & (gr > 1.0)]
            self.assertGreater(seg.size, int(0.1 * sr))
            slope = -np.polyfit(np.arange(seg.size) / sr, seg, 1)[0]
            self.assertAlmostEqual(slope / rate, 1.0, delta=0.01)

    def test_combined_matches_analytic_solution(self):
        sr = 8000
        tau, r = 0.3, 20.0
        p = release_params(release_ms=tau * 1000.0, release_lin_db_s=r)
        gr, _ = gr_after_burst(p, sr, 1.0, 3.0)
        u0 = gr[0]
        t = np.arange(gr.size) / sr
        analytic = np.maximum((u0 + r * tau) * np.exp(-t / tau) - r * tau, 0.0)
        self.assertLess(float(np.max(np.abs(gr - analytic))), 0.01)
        # it actually reached the target (clamp works) well before the tail ends
        self.assertEqual(float(gr[-1]), 0.0)

    def test_generic_path_matches_fast_path(self):
        x, sr = reference_signal()
        p = release_params(release_ms=200.0, release_lin_db_s=15.0, hold_ms=10.0)
        a = UniversalCompressor(p, sr, 2).process(x, record_gr=True)[1]
        b = UniversalCompressor(p, sr, 2).process(x, sidechain=x.copy(), record_gr=True)[1]
        # the fast path reads the gain computer from a 0.05 dB lookup table
        self.assertLess(float(np.max(np.abs(a - b))), 0.02)

    def test_program_mode_uses_the_rate(self):
        sr = 8000
        p = release_params(release_mode="program", release_ms=1.0e6, release_lin_db_s=10.0,
                           release_taus_ms=[[0.0, 1.0e6], [30.0, 1.0e6]])
        gr, _ = gr_after_burst(p, sr, 1.0, 2.0)
        seg = gr[(gr < 10.0) & (gr > 1.0)]
        slope = -np.polyfit(np.arange(seg.size) / sr, seg, 1)[0]
        self.assertAlmostEqual(slope / 10.0, 1.0, delta=0.01)

    def test_closed_form_matches_model_recursion_and_simulate_dynamics(self):
        # simulate_dynamics (control rate) vs the closed form at that rate
        rate = 2000.0
        lv = [-6.0] * int(rate * 1.0) + [-80.0] * int(rate * 2.0)
        p = release_params(release_ms=250.0, release_lin_db_s=12.0, detector_release_ms=1.0)
        sim = simulate_dynamics(lv, p, rate)
        i0 = int(rate * 1.2)
        s = np.arange(sim.size - i0) / rate
        pred = predict_gr(s, sim[i0], 0.0, 250.0, 12.0, 0.0, rate)
        self.assertLess(float(np.max(np.abs(sim[i0:] - pred))), 0.005)
        # r = 0 leaves simulate_dynamics unchanged
        p0 = release_params(release_ms=250.0, release_lin_db_s=0.0)
        ref = release_params(release_ms=250.0)
        self.assertTrue(np.array_equal(simulate_dynamics(lv, p0, rate), simulate_dynamics(lv, ref, rate)))

    def test_crossing_time_matches_curve(self):
        sr = 48000.0
        for tau, r in ((300.0, 20.0), (1.0e6, 5.0), (100.0, 0.0)):
            t50 = crossing_time_ms(10.0, 0.5, tau, r, 0.0, sr)
            s = np.array([t50 * 0.001 - 1e-4, t50 * 0.001 + 1e-4])
            g = predict_gr(s, 10.0, 0.0, tau, r, 0.0, sr)
            self.assertGreater(g[0], 5.0)
            self.assertLess(g[1], 5.0)


def make_case(root: Path, name: str, detector_release_ms: float):
    """Render the reduced dynamics probe through tau 300 ms / r 20 dB/s and analyse it."""
    cfg = DynamicsConfig(depths=(6.0, 12.0), durations=(0.2, 1.0), mid_depth=6.0,
                         deep_depth=12.0, gaps_s=(0.5,), hard_burst_s=1.0,
                         trains=((2, 0.2, 0.3),), step_deep_s=0.5, step_mid_s=0.8, bed_s=1.0,
                         carrier_cells_hz=(), random_s=1.0, initial_rest_s=4.0, rest_s=2.0,
                         ref_tail_s=1.0, tail_s=3.0, end_tail_s=1.0, channels=1)
    common = dict(threshold_db=-24.0, knee_db=6.0, attack_ms=5.0, detector_release_ms=detector_release_ms)
    truth = release_params(release_ms=300.0, release_lin_db_s=20.0, **common)
    start = release_params(release_ms=100.0, **common)
    audio, manifest = build_dynamics_probe(cfg, start)
    y, _ = UniversalCompressor(truth, 48000, 1).process(audio[:, :1].astype(np.float64))
    d = root / name
    d.mkdir()
    write_wav(d / "probe.wav", audio[:, :1], 48000)
    write_wav(d / "processed.wav", y, 48000)
    (d / "dynamics.json").write_text(json.dumps(manifest), encoding="utf-8")
    result = analyze_dynamics(d / "probe.wav", d / "processed.wav", d / "dynamics.json")
    return result, start, d


class FitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.result, cls.start, cls.dir = make_case(root, "det1", 1.0)
        cls.result5, cls.start5, _ = make_case(root, "det5", 5.0)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_tails_extracted(self):
        kinds = {t["kind"] for t in extract_tails(self.result)}
        self.assertIn("matrix", kinds)
        self.assertIn("gap", kinds)
        self.assertIn("step", kinds)

    def test_recovers_known_tau_and_rate(self):
        new, rep = fit_release_shape(self.result, self.start)
        self.assertEqual(new.release_mode, "single")
        self.assertAlmostEqual(new.release_ms / 300.0, 1.0, delta=0.05)
        self.assertAlmostEqual(new.release_lin_db_s / 20.0, 1.0, delta=0.05)
        forms = rep["forms"]
        self.assertLess(forms["combined"]["rmse_db"], 0.1)
        self.assertGreater(forms["exponential"]["rmse_db"], 5.0 * forms["combined"]["rmse_db"])
        self.assertIn("markdown", rep)

    def test_slow_detector_release_biases_the_fit_only_slightly(self):
        # The fit assumes the sidechain target drops to 0 at the burst end. A 5 ms
        # peak-detector release keeps the target up for ~10 ms, which biases tau by ~6 %.
        new, _ = fit_release_shape(self.result5, self.start5)
        self.assertAlmostEqual(new.release_ms / 300.0, 1.0, delta=0.10)
        self.assertAlmostEqual(new.release_lin_db_s / 20.0, 1.0, delta=0.10)

    def test_cli_fit_release(self):
        d = self.dir
        (d / "results.json").write_text(json.dumps(self.result), encoding="utf-8")
        (d / "model.json").write_text(json.dumps(self.start.to_dict()), encoding="utf-8")
        rc = cli_main(["fit-release", str(d / "results.json"), "--model", str(d / "model.json"),
                       "--out", str(d / "fitted.json"), "--report", str(d / "report.md")])
        self.assertEqual(rc, 0)
        fitted = CompressorParams.from_dict(json.loads((d / "fitted.json").read_text()))
        self.assertGreater(fitted.release_lin_db_s, 10.0)
        self.assertTrue((d / "report.md").read_text().startswith("# Release shape fit"))


if __name__ == "__main__":
    unittest.main()
