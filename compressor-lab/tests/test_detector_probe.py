"""Detector frequency-response probe (Revision 8): probe sanity, the complex transfer measured on
synthetic renders through complens.model.UniversalCompressor, the first-order description and
fit_detector (peak vs RMS, RMS windows). unittest, numpy only."""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from complens import detector_probe as dp  # noqa: E402
from complens.audio import read_wav, write_wav  # noqa: E402
from complens.cli import main as cli_main  # noqa: E402
from complens.distortion_probe import Aligned  # noqa: E402
from complens.markers import find_markers  # noqa: E402
from complens.model import CompressorParams, UniversalCompressor, save_params  # noqa: E402

SR = 16000
# fast gain smoothing, so that the detector (not the attack / release) dominates the response
BASE = dict(threshold_db=-24.0, ratio=4.0, knee_db=0.0, attack_ms=1.0, release_ms=3.0)
REF = CompressorParams(**BASE)
RATES = (1.0, 2.5, 6.0, 15.0, 40.0, 100.0)
CFG = dp.DetectorConfig(sample_rate=SR, rates_hz=RATES, settle_s=1.0, initial_settle_s=3.0)
LAT = 37.0
DUTS = {
    "peak 5 ms": dict(detector="peak", detector_release_ms=5.0),
    "peak 50 ms": dict(detector="peak", detector_release_ms=50.0),
    "rms 10 ms": dict(detector="rms", rms_window_ms=10.0),
    "rms 30 ms": dict(detector="rms", rms_window_ms=30.0),
    "rms 100 ms": dict(detector="rms", rms_window_ms=100.0),
}


def run_cli(*argv: str) -> int:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return cli_main(list(argv))


class ProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audio, cls.man = dp.build_detector_probe(REF, dp.DetectorConfig(), markers=True)

    def test_duration_and_level(self):
        d = self.man["duration"]
        print(f"detector probe duration {d:.1f} s (12 rates, default config)")
        self.assertGreater(d, 60.0)
        self.assertLess(d, dp.MAX_DURATION_S)
        peak = float(np.max(np.abs(self.audio)))
        self.assertLess(peak, 0.95)
        self.assertLessEqual(self.man["peak_dbfs"], -0.9)
        self.assertAlmostEqual(20 * np.log10(peak), self.man["peak_dbfs"], places=2)
        self.assertAlmostEqual(self.man["plan"]["predicted_gr_db"], 8.0, delta=0.1)

    def test_rates_and_cycles(self):
        mods = [s for s in self.man["segments"] if s["kind"] == "det_mod"]
        f = np.array([s["rate_hz"] for s in mods])
        self.assertEqual(len(f), 12)
        self.assertAlmostEqual(f[0], 0.3)
        self.assertAlmostEqual(f[-1], 100.0)
        self.assertTrue(np.allclose(np.diff(np.log(f)), np.diff(np.log(f))[0]))     # log spaced
        for s in mods:
            self.assertGreaterEqual(s["cycles"], 6)
            self.assertAlmostEqual(s["duration"] * s["rate_hz"], s["cycles"], places=3)   # whole cycles
        # settling segment after every rate, at the unmodulated level
        kinds = [s["kind"] for s in self.man["segments"] if s["kind"] in ("det_mod", "det_settle")]
        self.assertEqual(kinds[1::2], ["det_mod"] * 12)
        self.assertEqual(kinds[2::2], ["det_settle"] * 12)
        self.assertEqual(kinds[0], "det_settle")        # initial settle at the carrier level

    def test_modulation_depth(self):
        """+-1.5 dB: the envelope of the probe swings by the configured depth."""
        s = next(s for s in self.man["segments"] if s["kind"] == "det_mod" and s["rate_hz"] > 5)
        a = int(round(s["start"] * 48000))
        e = dp.envelope_db(self.audio[a:a + int(s["duration"] * 48000), 0], 1000.0, 48000)[200:-200]
        self.assertAlmostEqual(0.5 * (e.max() - e.min()), 1.5, delta=0.05)

    def test_markers_compatible(self):
        mk = find_markers(self.audio, self.man, 48000)
        self.assertTrue(mk["found"])
        self.assertAlmostEqual(mk["latency_start_samples"], 0.0, delta=0.05)

    def test_write_44k1(self):
        with tempfile.TemporaryDirectory() as td:
            wav, js, man = dp.write_detector_probe(td, REF, dp.DetectorConfig(sample_rate=44100))
            x, sr = read_wav(wav)
            self.assertEqual(sr, 44100)
            self.assertLess(float(np.max(np.abs(x))), 1.0)


class FirstOrderTests(unittest.TestCase):
    def test_recovers_tau_and_gain(self):
        f = np.array(dp.DEFAULT_RATES_HZ)
        for tau in (0.004, 0.02, 0.15):
            h = 0.8 / (1 + 2j * np.pi * f * tau)
            fo = dp.first_order_fit(f, h)
            self.assertAlmostEqual(fo["tau_ms"], tau * 1000, delta=0.02 * tau * 1000)
            self.assertAlmostEqual(fo["h0"], 0.8, delta=0.01)
            self.assertAlmostEqual(fo["corner_hz"], 1 / (2 * np.pi * tau), delta=0.03 / (2 * np.pi * tau))


class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audio, cls.man = dp.build_detector_probe(REF, CFG, markers=False)
        cls.out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name, kw in DUTS.items():
            p = CompressorParams(**{**BASE, **kw})
            y, gr = UniversalCompressor(p, SR, 1).process(cls.audio, record_gr=True)
            cls.out[name] = (y, gr[:, 0])

    def analyze(self, y: np.ndarray, noise_db: float | None = None) -> dict:
        y = y[:, 0]
        if noise_db is not None:
            y = y + np.random.default_rng(1).normal(0.0, 10 ** (noise_db / 20), y.shape)
        al = Aligned(self.audio[:, 0], y, SR, lambda p: 0.0, 1.0, None)
        return dp.analyze_aligned(al, self.man)

    def test_transfer_matches_direct_gr_demodulation(self):
        for name, (y, gr) in self.out.items():
            res = self.analyze(y)
            direct = dp.transfer_from_gr(gr, self.man)
            meas = np.array([complex(r["h_re"], r["h_im"]) for r in res["rates"]])
            self.assertTrue(all(r["valid"] for r in res["rates"]))
            # the lock-in envelope reads the same GR modulation as the model's own GR trace
            self.assertLess(float(np.max(np.abs(meas - direct))), 0.02, name)

    def test_static_slope_and_roll_off(self):
        res = self.analyze(self.out["peak 5 ms"][0])
        r0, r_last = res["rates"][0], res["rates"][-1]
        self.assertAlmostEqual(r0["mag"], 1 - 1 / 4.0, delta=0.03)       # 4:1 hard knee: slope 0.75
        self.assertAlmostEqual(r0["phase_deg"], 0.0, delta=5.0)
        self.assertLess(r_last["mag"], 0.6 * r0["mag"])                  # rolls off at 100 Hz
        self.assertLess(r_last["phase_deg"], -20.0)                      # and lags
        self.assertAlmostEqual(r0["level_mod_db"], 1.5, delta=0.05)
        # the slower the detector the lower the corner
        corners = {n: self.analyze(self.out[n][0])["first_order"]["corner_hz"]
                   for n in ("peak 5 ms", "rms 10 ms", "rms 30 ms", "rms 100 ms")}
        self.assertGreater(corners["peak 5 ms"], corners["rms 10 ms"])
        self.assertGreater(corners["rms 10 ms"], corners["rms 30 ms"])
        self.assertGreater(corners["rms 30 ms"], corners["rms 100 ms"])

    def make_sim(self):
        def simulate(params):
            p = CompressorParams(**{**BASE, **params})
            _, gr = UniversalCompressor(p, SR, 1).process(self.audio, record_gr=True)
            return gr[:, 0]
        return simulate

    def test_fit_detector_tells_peak_from_rms_and_windows(self):
        sim = self.make_sim()
        rows = []
        # current model deliberately wrong: a 5 ms peak detector
        current = dict(detector="peak", detector_release_ms=5.0)
        for name, truth in DUTS.items():
            res = self.analyze(self.out[name][0], noise_db=-85.0)
            fit = dp.fit_detector(sim, res, manifest=self.man, current=current)
            best = fit["best"]["params"]
            rows.append((name, best, round(fit["best"]["error"], 4), round(fit["current"]["error"], 4),
                         round(fit["improvement"], 2), fit["improved"]))
            for k, v in truth.items():
                self.assertEqual(best.get(k), v, f"{name}: picked {best}")
            self.assertEqual(best["detector"], truth["detector"])
            if name == "peak 5 ms":                     # the current model is right: no improvement
                self.assertFalse(fit["improved"])
            else:
                self.assertTrue(fit["improved"], f"{name}: {fit['improvement']}")
                self.assertGreater(fit["improvement"], 0.5)
        print("fit_detector (truth, best, err best, err current(peak 5), improvement, improved):")
        for r in rows:
            print("  ", r)

    def test_silent_take_is_invalid(self):
        res = self.analyze(np.zeros_like(self.audio))
        self.assertFalse(res["valid"])
        self.assertIn("no signal", res["reasons"][0])
        self.assertIsNone(res["first_order"]["tau_ms"])
        json.dumps(res, allow_nan=False)
        with self.assertRaises(ValueError):
            dp.fit_detector(self.make_sim(), res, manifest=self.man)
        noise = np.random.default_rng(9).normal(0.0, 10 ** (-90 / 20), self.audio.shape)
        self.assertFalse(self.analyze(noise)["valid"])
        # a take with makeup or attenuation inside the tolerance is still valid
        self.assertTrue(self.analyze(self.out["peak 5 ms"][0] * 10 ** (15 / 20))["valid"])
        with tempfile.TemporaryDirectory() as td:
            wav, js, _ = dp.write_detector_probe(td, REF, CFG)
            write_wav(Path(td) / "silent.wav", np.zeros_like(self.audio), SR)
            self.assertEqual(run_cli("analyze-detector", str(wav), str(Path(td) / "silent.wav"),
                                     "--out", str(Path(td) / "o")), 3)

    def test_noisy_take_fails_the_snr_gate(self):
        lvl = float(self.man["plan"]["ref_level_db"])
        y = self.out["peak 5 ms"][0]
        rng = np.random.default_rng(11)
        for margin, valid in ((5.0, False), (20.0, True), (45.0, True)):
            res = self.analyze(y + rng.normal(0.0, 10 ** ((lvl - margin) / 20), y.shape))
            self.assertEqual(res["valid"], valid, (margin, res.get("reasons")))
            if not valid:
                self.assertIn("too noisy", res["reasons"][0])
                self.assertEqual(res["rates"], [])
                self.assertAlmostEqual(res["tone_db"] - res["floor_db"], margin, delta=2.0)
                json.dumps(res, allow_nan=False)
                with self.assertRaises(ValueError):
                    dp.fit_detector(self.make_sim(), res, manifest=self.man)

    def test_fit_detector_off_grid_truth_picks_type_and_neighbour(self):
        """The unit's detector is not one of the candidates: type right, window / release adjacent."""
        sim = self.make_sim()
        for truth, ok_type, ok_vals in (
                (dict(detector="rms", rms_window_ms=20.0), "rms", (10.0, 30.0)),
                (dict(detector="peak", detector_release_ms=12.0), "peak", (5.0, 20.0))):
            p = CompressorParams(**{**BASE, **truth})
            y, _ = UniversalCompressor(p, SR, 1).process(self.audio)
            fit = dp.fit_detector(sim, self.analyze(y, noise_db=-85.0), manifest=self.man)
            best = fit["best"]["params"]
            self.assertEqual(best["detector"], ok_type, f"{truth}: {best}")
            self.assertIn(best.get("rms_window_ms", best.get("detector_release_ms")), ok_vals, str(best))
            print("fit_detector off grid:", truth, "->", best, round(fit["best"]["error"], 4))

    def test_fit_accepts_transfer_arrays_and_default_candidates(self):
        res = self.analyze(self.out["rms 30 ms"][0])
        meas = np.array([complex(r["h_re"], r["h_im"]) for r in res["rates"]])

        def simulate(params):                       # a closed-form detector: first order in power
            tau = params.get("rms_window_ms", 5.0) * 1e-3
            return 0.75 / (1 + 2j * np.pi * np.array(RATES) * tau)

        fit = dp.fit_detector(simulate, meas)
        self.assertEqual(len(fit["candidates"]), len(dp.default_candidates()))
        self.assertIn(fit["best"]["params"].get("rms_window_ms"), (10.0, 30.0, 100.0))

    def test_through_files_markers_latency_and_cli(self):
        audio, man = dp.build_detector_probe(REF, CFG, markers=True)
        p = CompressorParams(**{**BASE, **DUTS["rms 30 ms"]})
        y, _ = UniversalCompressor(p, SR, 1).process(audio)
        lag = int(LAT)
        rec = np.zeros_like(y)
        rec[lag:] = y[:y.shape[0] - lag]
        rec += np.random.default_rng(2).normal(0.0, 10 ** (-90 / 20), rec.shape)
        with tempfile.TemporaryDirectory() as td:
            wav, js, _ = dp.write_detector_probe(td, REF, CFG)
            write_wav(Path(td) / "rec.wav", rec, SR)
            res = dp.analyze_detector(wav, Path(td) / "rec.wav", js)
            self.assertTrue(res["markers"]["found"])
            ref_res = self.analyze(self.out["rms 30 ms"][0])
            for a, b in zip(res["rates"], ref_res["rates"]):
                self.assertAlmostEqual(a["mag"], b["mag"], delta=0.03)
                self.assertAlmostEqual(a["phase_deg"], b["phase_deg"], delta=4.0)
            mp = Path(td) / "model.json"
            save_params(dataclasses.replace(REF, detector="rms", rms_window_ms=30.0), mp)
            out = Path(td) / "out"
            self.assertEqual(run_cli("analyze-detector", str(wav), str(Path(td) / "rec.wav"),
                                     "--out", str(out), "--model", str(mp)), 0)
            j = json.loads((out / "detector.json").read_text())
            self.assertEqual(j["fit"]["best"]["params"], {"detector": "rms", "rms_window_ms": 30.0})
            self.assertFalse(j["fit"]["improved"])           # the current model is already the best
            self.assertEqual(run_cli("make-probe", "detector", "--model", str(mp), "--out",
                                     str(Path(td) / "p"), "--sr", "24000"), 0)


if __name__ == "__main__":
    unittest.main()
