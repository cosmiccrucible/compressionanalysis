"""Hysteresis probe (Revision 8): probe sanity, verdicts on synthetic renders, fit_hysteresis.

The model has no hysteresis yet (another executor adds it), so the "true hysteresis" data come from
a small local reference simulator of the Revision 8 contract: a play operator on the detector level
in dB, lvl_eff = min(max(lvl_eff, lvl - h/2), lvl + h/2), then the static curve, then a first-order
release (instant attack) per step. Memory-only and null cases use the real UniversalCompressor.
unittest, numpy only."""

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

from complens import hysteresis_probe as hp  # noqa: E402
from complens.audio import read_wav, write_wav  # noqa: E402
from complens.cli import main as cli_main  # noqa: E402
from complens.distortion_probe import Aligned  # noqa: E402
from complens.dynamics_probe import LevelPlanner  # noqa: E402
from complens.markers import find_markers  # noqa: E402
from complens.model import CompressorParams, UniversalCompressor, save_params, target_gr  # noqa: E402

SR = 24000
BASE = dict(threshold_db=-24.0, ratio=4.0, knee_db=0.0, detector="peak", detector_release_ms=5.0,
            attack_ms=5.0, release_ms=100.0)
REF = CompressorParams(**BASE)
LAT = 91.3


def run_cli(*argv: str) -> int:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return cli_main(list(argv))


class RefSim:
    """Revision 8 reference: play operator on the detector level (dB) per step + first-order release."""

    def __init__(self, params: CompressorParams, manifest: dict, tau_s: float):
        self.p, self.man, self.tau = params, manifest, tau_s
        self.pl = LevelPlanner(params, manifest["sample_rate"], manifest["config"]["freq_hz"], channels=1)

    def absolute(self, h: float) -> list[tuple[dict, float]]:
        """[(segment, GR at the end of the segment)] for the steps and the rest segment."""
        out = []
        eff = None
        gr = 0.0
        for s in self.man["segments"]:
            if s["kind"] not in ("hyst_step", "rest"):
                continue
            lvl = self.pl.detector_peak_db(s["level_db"])
            eff = lvl if eff is None else min(max(eff, lvl - h / 2.0), lvl + h / 2.0)
            tgt = target_gr(eff, self.p)
            if tgt >= gr:
                gr = tgt
            else:
                gr = tgt + (gr - tgt) * float(np.exp(-s["duration"] / self.tau))
            out.append((s, gr))
        return out

    def trace(self, h: float) -> np.ndarray:
        g = np.array([v for s, v in self.absolute(h) if s["kind"] == "hyst_step"])
        return g - float(np.mean(g[:hp.REST_STEPS]))

    def render(self, audio: np.ndarray, h: float) -> np.ndarray:
        """The probe through a unit whose GR is the per-step value (no transitions)."""
        y = audio.copy()
        for s, g in self.absolute(h):
            a = int(round(s["start"] * SR))
            b = int(round((s["start"] + s["duration"]) * SR))
            y[a:b] *= 10.0 ** (-g / 20.0)
        return y


def make_probe(markers: bool = False, sr: int = SR):
    return hp.build_hysteresis_probe(REF, hp.HysteresisConfig(sample_rate=sr), markers=markers)


def analyze_arrays(audio: np.ndarray, rec: np.ndarray, man: dict) -> dict:
    al = Aligned(audio[:, 0], rec[:, 0], SR, lambda p: 0.0, 1.0, None)
    return hp.analyze_aligned(al, man)


class ProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audio, cls.man = make_probe(markers=True, sr=48000)

    def test_duration_and_level(self):
        d = self.man["duration"]
        self.assertGreater(d, 100.0)
        self.assertLess(d, hp.MAX_DURATION_S)
        self.assertEqual(self.audio.shape, (int(round(d * 48000)), 1))
        peak = float(np.max(np.abs(self.audio)))
        self.assertLess(peak, 0.95)                      # under 0 dBFS with headroom: no clipping
        self.assertAlmostEqual(20 * np.log10(peak), self.man["peak_dbfs"], places=2)
        self.assertLessEqual(self.man["peak_dbfs"], -0.9)
        self.assertGreater(self.man["peak_dbfs"], -20.0)

    def test_staircase_plan(self):
        pl = self.man["plan"]
        lv = np.asarray(pl["levels_db"])
        self.assertTrue(np.allclose(np.diff(lv), 2.0))
        self.assertAlmostEqual(lv[0], pl["threshold_level_db"] - 10.0, delta=0.01)
        self.assertGreaterEqual(pl["predicted_gr_db"][-1], 12.0)
        self.assertLessEqual(pl["predicted_gr_db"][-1], 16.5)
        steps = [s for s in self.man["segments"] if s["kind"] == "hyst_step"]
        k = len(lv) - 1
        self.assertEqual(len(steps), 2 * (2 * k + 1))
        for name, dwell in (("short", 0.75), ("long", 3.0)):
            st = [s for s in steps if s["staircase"] == name]
            self.assertEqual(len(st), 2 * k + 1)
            self.assertTrue(all(abs(s["duration"] - dwell) < 1e-6 for s in st))
            self.assertEqual([s["direction"] for s in st], ["up"] * (k + 1) + ["down"] * k)
        for s in steps:                                  # the settle windows fit into the dwell
            self.assertGreater(s["duration"], 2 * self.man["config"]["window_s"] + 0.05)

    def test_markers_compatible(self):
        mk = find_markers(self.audio, self.man, 48000)
        self.assertTrue(mk["found"])
        self.assertAlmostEqual(mk["latency_start_samples"], 0.0, delta=0.05)
        last = [s for s in self.man["segments"] if s["kind"] != "align_marker"][-1]  # before the end clicks
        self.assertLess(last["start"] + last["duration"], self.man["markers"]["end"]["samples"][0] / 48000)

    def test_write_and_sample_rate(self):
        with tempfile.TemporaryDirectory() as td:
            wav, js, man = hp.write_hysteresis_probe(td, REF, hp.HysteresisConfig(sample_rate=44100))
            x, sr = read_wav(wav)
            self.assertEqual(sr, 44100)
            self.assertEqual(man["sample_rate"], 44100)
            self.assertIn("markers", json.loads(js.read_text()))
            self.assertLess(float(np.max(np.abs(x))), 1.0)


class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audio, cls.man = make_probe()

    def render(self, **kw):
        p = CompressorParams(**{**BASE, **kw})
        y, gr = UniversalCompressor(p, SR, 1).process(self.audio, record_gr=True)
        return y, gr

    def test_plain_model_has_no_loop(self):
        y, gr = self.render()
        res = analyze_arrays(self.audio, y, self.man)
        self.assertEqual(res["verdict"], "none", res)
        self.assertLess(res["width_long_db"], hp.LOOP_MIN_DB)
        self.assertLess(res["width_short_db"], hp.LOOP_MIN_DB)
        # the settled-GR extraction from the model's own GR trace agrees with the audio analysis
        tr = hp.settled_from_gr(gr, self.man)
        self.assertLess(float(np.max(np.abs(tr - np.asarray(res["trace_gr_db"])))), 0.05)

    def test_slow_release_is_memory_only(self):
        models = {
            "opto": dict(release_mode="opto", opto_weights=[0.5, 0.3, 0.2], opto_charge_ms=[10, 60, 400],
                         opto_release_ms=[60, 500, 4000], opto_dose_k=1.0),
            "slow 1.5 s": dict(release_ms=1500.0),
        }
        for name, kw in models.items():
            y, _ = self.render(**kw)
            res = analyze_arrays(self.audio, y, self.man)
            self.assertEqual(res["verdict"], "memory-only", f"{name}: {res['reasons']}")
            self.assertGreater(res["width_short_db"], 1.0, name)
            self.assertLess(res["width_ratio"], hp.SHRINK_RATIO, name)


class HysteresisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audio, cls.man = make_probe()

    def test_true_hysteresis_verdict_and_width(self):
        for h in (1.0, 2.0, 3.0):
            sim = RefSim(REF, self.man, tau_s=0.1)
            res = analyze_arrays(self.audio, sim.render(self.audio, h), self.man)
            self.assertEqual(res["verdict"], "hysteresis", f"h={h}: {res['reasons']}")
            self.assertAlmostEqual(res["width_long_db"], h, delta=0.3)
            self.assertAlmostEqual(res["width_short_db"], h, delta=0.3)

    def test_fit_recovers_h_through_files_and_markers(self):
        """Full chain: probe wav with markers, latency and noise, analyze_hysteresis, fit_hysteresis."""
        audio, man = make_probe(markers=True)
        sim = RefSim(REF, man, tau_s=0.3)
        h_true = 1.5
        rng = np.random.default_rng(3)
        y = sim.render(audio, h_true)
        n = y.shape[0]
        lag = int(round(LAT))
        rec = np.zeros_like(y)
        rec[lag:] = y[:n - lag]
        rec += rng.normal(0.0, 10 ** (-100 / 20), rec.shape)
        with tempfile.TemporaryDirectory() as td:
            wav, js, _ = hp.write_hysteresis_probe(td, REF, hp.HysteresisConfig(sample_rate=SR))
            write_wav(Path(td) / "rec.wav", rec, SR)
            res = hp.analyze_hysteresis(wav, Path(td) / "rec.wav", js)
            self.assertTrue(res["markers"]["found"])
            self.assertAlmostEqual(res["markers"]["latency_start_samples"], lag, delta=0.5)
            self.assertEqual(res["verdict"], "hysteresis")
            fit = hp.fit_hysteresis(sim.trace, res)
            self.assertAlmostEqual(fit["h_db"], h_true, delta=0.3)
            self.assertTrue(fit["significant"])
            # CLI round trip (analysis only, no model)
            out = Path(td) / "out"
            self.assertEqual(run_cli("analyze-hysteresis", str(wav), str(Path(td) / "rec.wav"),
                                     "--out", str(out)), 0)
            self.assertEqual(json.loads((out / "hysteresis.json").read_text())["verdict"], "hysteresis")

    def test_fit_recovers_h_range_and_memory(self):
        errs = []
        for tau in (0.1, 1.0):
            for h in (0.8, 1.5, 3.0, 4.5):
                sim = RefSim(REF, self.man, tau_s=tau)
                meas = analyze_arrays(self.audio, sim.render(self.audio, h), self.man)
                fit = hp.fit_hysteresis(sim.trace, meas)
                errs.append((tau, h, round(fit["h_db"], 3)))
                self.assertAlmostEqual(fit["h_db"], h, delta=0.3, msg=f"tau {tau} h {h}")
                self.assertTrue(fit["significant"], f"tau {tau} h {h}")
        print("fit_hysteresis (tau s, h true, h fitted):", errs)

    def test_memory_only_is_not_significant(self):
        for tau in (0.1, 1.5, 4.0):
            sim = RefSim(REF, self.man, tau_s=tau)
            meas = analyze_arrays(self.audio, sim.render(self.audio, 0.0), self.man)
            fit = hp.fit_hysteresis(sim.trace, meas)
            self.assertFalse(fit["significant"], f"tau {tau}: {fit['h_db']}")
            self.assertLess(fit["h_db"], hp.FIT_H_MIN_DB, f"tau {tau}")

    def test_noise_only_trace_is_not_significant(self):
        sim = RefSim(REF, self.man, tau_s=0.1)
        rng = np.random.default_rng(5)
        noisy = sim.trace(0.0) + rng.normal(0.0, 0.08, sim.trace(0.0).size)
        fit = hp.fit_hysteresis(sim.trace, noisy)
        self.assertFalse(fit["significant"], fit["h_db"])

    def test_fit_checks_trace_length(self):
        with self.assertRaises(ValueError):
            hp.fit_hysteresis(lambda h: np.zeros(3), np.zeros(5))

    def test_verdict_function(self):
        self.assertEqual(hp.hysteresis_verdict(0.1, 0.1)[0], "none")
        self.assertEqual(hp.hysteresis_verdict(2.0, 1.9)[0], "hysteresis")
        self.assertEqual(hp.hysteresis_verdict(6.0, 1.0)[0], "memory-only")
        self.assertEqual(hp.hysteresis_verdict(None, 1.0)[0], "inconclusive")


class BudgetTests(unittest.TestCase):
    """Gentle-ratio units used to be refused (over 180 s): the plan now fits a 150 s budget."""

    def test_gentle_ratios_fit_the_budget(self):
        rows = []
        for kw in (dict(ratio=1.5, knee_db=6.0), dict(ratio=2.0, knee_db=0.0), dict(ratio=1.2, knee_db=10.0),
                   dict(ratio=4.0, knee_db=0.0)):
            for thr in (-24.0, -50.0):
                p = CompressorParams(**{**BASE, **kw, "threshold_db": thr})
                with tempfile.TemporaryDirectory() as td:
                    wav, js, man = hp.write_hysteresis_probe(td, p, hp.HysteresisConfig(sample_rate=16000))
                self.assertLessEqual(man["duration"], 150.0, (kw, thr))
                pl = man["plan"]
                lv = np.asarray(pl["levels_db"])
                self.assertTrue(np.allclose(np.diff(lv), pl["step_db"]))
                self.assertLessEqual(man["peak_dbfs"], -0.9)
                steps = [s for s in man["segments"] if s["kind"] == "hyst_step"]
                self.assertEqual(len(steps), 2 * (2 * (len(lv) - 1) + 1))
                rows.append((kw["ratio"], kw["knee_db"], thr, round(man["duration"], 1), pl["step_db"],
                             pl["top_gr_db"], len(pl["warnings"])))
                if pl["step_db"] != 2.0:
                    self.assertTrue(any("widened" in w for w in pl["warnings"]))
        print("hysteresis plan (ratio, knee, thr, duration s, step dB, top GR dB, warnings):")
        for r in rows:
            print("  ", r)

    def test_top_gr_is_reduced_with_a_warning_when_steps_do_not_help(self):
        p = CompressorParams(**{**BASE, "ratio": 1.5, "knee_db": 6.0, "threshold_db": -50.0})
        _, man = hp.build_hysteresis_probe(p, hp.HysteresisConfig(sample_rate=16000, budget_s=75.0),
                                           markers=True)
        self.assertLessEqual(man["duration"], 75.0)
        pl = man["plan"]
        self.assertEqual(pl["step_db"], 4.0)
        self.assertLess(pl["top_gr_db"], 14.0)
        self.assertTrue(any("top GR reduced" in w for w in pl["warnings"]), pl["warnings"])
        self.assertGreaterEqual(len(pl["levels_db"]), hp.MIN_STEPS_UP + 1)

    def test_widened_grid_still_measures_the_loop(self):
        p = CompressorParams(**{**BASE, "ratio": 2.0, "threshold_db": -50.0})
        audio, man = hp.build_hysteresis_probe(p, hp.HysteresisConfig(sample_rate=SR), markers=False)
        self.assertGreater(man["plan"]["step_db"], 2.0)
        sim = RefSim(p, man, tau_s=0.1)
        res = analyze_arrays(audio, sim.render(audio, 2.0), man)
        self.assertEqual(res["verdict"], "hysteresis")
        self.assertAlmostEqual(res["width_long_db"], 2.0, delta=0.4)


class PresenceTests(unittest.TestCase):
    def test_silent_take_is_invalid(self):
        audio, man = make_probe()
        res = analyze_arrays(audio, np.zeros_like(audio), man)
        self.assertFalse(res["valid"])
        self.assertEqual(res["verdict"], "invalid")
        self.assertIn("no signal", res["reasons"][0])
        json.dumps(res, allow_nan=False)
        with self.assertRaises(ValueError):
            hp.fit_hysteresis(lambda h: np.zeros(3), res)
        noise = np.random.default_rng(1).normal(0.0, 10 ** (-90 / 20), audio.shape)
        self.assertEqual(analyze_arrays(audio, noise, man)["verdict"], "invalid")

    def test_noisy_take_fails_the_snr_gate(self):
        audio, man = make_probe()
        lvl = float(man["plan"]["levels_db"][0])          # the rested tone, dB rms
        rng = np.random.default_rng(2)
        for margin, valid in ((5.0, False), (20.0, True), (45.0, True)):
            noise = rng.normal(0.0, 10 ** ((lvl - margin) / 20), audio.shape)
            res = analyze_arrays(audio, audio + noise, man)
            self.assertEqual(res["valid"], valid, (margin, res.get("reasons")))
            if not valid:
                self.assertEqual(res["verdict"], "invalid")
                self.assertIn("too noisy", res["reasons"][0])
                self.assertAlmostEqual(res["tone_db"] - res["floor_db"], margin, delta=4.0)   # mean of the 3 rested steps
                json.dumps(res, allow_nan=False)
                with self.assertRaises(ValueError):
                    hp.fit_hysteresis(lambda h: np.zeros(3), res)

    def test_silent_take_through_the_cli(self):
        audio, man = make_probe()
        with tempfile.TemporaryDirectory() as td:
            wav, js, _ = hp.write_hysteresis_probe(td, REF, hp.HysteresisConfig(sample_rate=SR))
            write_wav(Path(td) / "silent.wav", np.zeros_like(audio), SR)
            self.assertEqual(run_cli("analyze-hysteresis", str(wav), str(Path(td) / "silent.wav"),
                                     "--out", str(Path(td) / "o")), 3)
            j = json.loads((Path(td) / "o" / "hysteresis.json").read_text())
            self.assertEqual(j["verdict"], "invalid")

    def test_loud_take_passes_the_gate(self):
        audio, man = make_probe()
        for gain_db in (-20.0, 0.0, 20.0):                # makeup / attenuation within the tolerance
            res = analyze_arrays(audio, audio * 10 ** (gain_db / 20), man)
            self.assertTrue(res["valid"], gain_db)


class RealDspTests(unittest.TestCase):
    """fit_hysteresis against the model's own play operator (UniversalCompressor.hysteresis_db)."""

    SR8 = 8000

    @classmethod
    def setUpClass(cls):
        cls.audio, cls.man = hp.build_hysteresis_probe(REF, hp.HysteresisConfig(sample_rate=cls.SR8))

    def unit_analysis(self, **kw) -> dict:
        y, _ = UniversalCompressor(CompressorParams(**{**BASE, **kw}), self.SR8, 1).process(self.audio)
        al = Aligned(self.audio[:, 0], y[:, 0], self.SR8, lambda p: 0.0, 1.0, None)
        return hp.analyze_aligned(al, self.man)

    def simulate(self, h: float) -> np.ndarray:
        p = dataclasses.replace(REF, hysteresis_db=float(h))
        _, gr = UniversalCompressor(p, self.SR8, 1).process(self.audio, record_gr=True)
        return hp.settled_from_gr(gr, self.man, self.SR8)

    def test_recovers_h2_and_h0_is_not_significant(self):
        grid = np.arange(0.0, 4.01, 0.5)
        res = self.unit_analysis(hysteresis_db=2.0)
        self.assertEqual(res["verdict"], "hysteresis")
        fit = hp.fit_hysteresis(self.simulate, res, h_grid=grid, refine_iters=6)
        print("real DSP h=2:", round(fit["h_db"], 3), "error", round(fit["error_db"], 4),
              "error at 0", round(fit["error_at_zero"], 4), "significant", fit["significant"])
        self.assertAlmostEqual(fit["h_db"], 2.0, delta=0.3)
        self.assertTrue(fit["significant"])
        self.assertIn("error_at_zero", fit)
        res0 = self.unit_analysis()
        fit0 = hp.fit_hysteresis(self.simulate, res0, h_grid=grid, refine_iters=6)
        print("real DSP h=0:", round(fit0["h_db"], 3), "significant", fit0["significant"])
        self.assertFalse(fit0["significant"])
        self.assertLess(fit0["h_db"], hp.FIT_H_MIN_DB)


class CliTests(unittest.TestCase):
    def test_make_probe_hysteresis(self):
        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "model.json"
            save_params(REF, mp)
            self.assertEqual(run_cli("make-probe", "hysteresis", "--model", str(mp),
                                     "--out", str(Path(td) / "h"), "--sr", "24000"), 0)
            man = json.loads((Path(td) / "h" / "probe.json").read_text())
            self.assertEqual(man["probe_type"], "hysteresis")
            self.assertEqual(man["sample_rate"], 24000)


if __name__ == "__main__":
    unittest.main()
