"""Stereo link probe (Revision 8): probe sanity and the classifier on synthetic renders through
complens.model.UniversalCompressor with stereo_link max / mean / sum / independent, correlated
and uncorrelated cells separately (unittest, numpy only)."""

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

from complens import stereo_link_probe as sp  # noqa: E402
from complens.audio import read_wav, write_wav  # noqa: E402
from complens.cli import main as cli_main  # noqa: E402
from complens.markers import find_markers  # noqa: E402
from complens.model import CompressorParams, UniversalCompressor, save_params  # noqa: E402

SR = 12000
BASE = dict(threshold_db=-24.0, ratio=4.0, knee_db=0.0, detector="peak", detector_release_ms=5.0,
            attack_ms=2.0, release_ms=50.0)
REF = CompressorParams(**BASE)
LAT = 57.0
# short cells for the render tests (the default probe is 5 s per cell)
FAST = sp.StereoLinkConfig(sample_rate=SR, cell_s=2.0, rest_s=1.5)


def run_cli(*argv: str) -> int:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return cli_main(list(argv))


def render(audio: np.ndarray, **kw) -> np.ndarray:
    p = CompressorParams(**{**BASE, **kw})
    y, _ = UniversalCompressor(p, SR, 2).process(audio)
    return y


class ProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audio, cls.man = sp.build_stereo_link_probe(REF, sp.StereoLinkConfig(), markers=True)

    def test_duration_peak_channels(self):
        d = self.man["duration"]
        self.assertGreater(d, 90.0)
        self.assertLess(d, sp.MAX_DURATION_S)
        self.assertEqual(self.audio.shape, (int(round(d * 48000)), 2))
        peak = float(np.max(np.abs(self.audio)))
        self.assertLess(peak, 0.95)
        self.assertLessEqual(self.man["peak_dbfs"], -0.9)
        self.assertAlmostEqual(20 * np.log10(peak), self.man["peak_dbfs"], places=2)

    def test_cells_layout(self):
        cells = [s for s in self.man["segments"] if s["kind"] == "stereo_cell"]
        self.assertEqual(len(cells), 4 * len(sp.REL_DB))
        rel = [c["rel_db"] for c in cells if c["sweep"] == 0]
        self.assertEqual(rel, list(sp.REL_DB))
        self.assertEqual([c["main"] for c in cells[::5]], ["L", "L", "R", "R"])
        self.assertEqual([c["coherence"] for c in cells[::5]], ["corr", "uncorr", "corr", "uncorr"])
        lref = self.man["plan"]["reference_level_db"]
        for c in cells:
            main = next(t for t in c["tones"] if t["role"] == "main")
            self.assertEqual(main["channel"], 0 if c["main"] == "L" else 1)
            self.assertAlmostEqual(main["level_db"], lref, places=3)
            other = next(t for t in c["tones"] if t["role"] != "main")
            self.assertEqual(other["channel"], 1 - main["channel"])
            if c["silent"]:
                self.assertEqual(other["role"], "pilot")
                self.assertLess(other["level_db"], lref - 30.0)
            else:
                self.assertAlmostEqual(other["level_db"], lref + c["rel_db"], places=3)
                self.assertEqual(other["freq_hz"] == main["freq_hz"], c["coherence"] == "corr")
        self.assertAlmostEqual(self.man["plan"]["predicted_gr_db"], 10.0, delta=0.1)

    def test_silent_channel_only_carries_the_pilot(self):
        cfg = self.man["config"]
        c = next(s for s in self.man["segments"] if s["kind"] == "stereo_cell" and s["silent"]
                 and s["main"] == "L")
        a = int(round((c["start"] + 1.0) * 48000))
        x = self.audio[a:a + 48000, 1]
        self.assertAlmostEqual(sp.tone_db(x, cfg["pilot_hz"], 48000), self.man["plan"]["low_level_db"], delta=0.2)
        self.assertLess(sp.tone_db(x, cfg["tone_hz"], 48000), self.man["plan"]["low_level_db"] - 40.0)

    def test_markers_compatible(self):
        mk = find_markers(self.audio, self.man, 48000)
        self.assertTrue(mk["found"])
        self.assertAlmostEqual(mk["latency_start_samples"], 0.0, delta=0.05)
        mk1 = find_markers(self.audio, self.man, 48000, channel=1)
        self.assertTrue(mk1["found"])

    def test_write_44k1(self):
        with tempfile.TemporaryDirectory() as td:
            wav, js, man = sp.write_stereo_link_probe(td, REF, sp.StereoLinkConfig(sample_rate=44100))
            x, sr = read_wav(wav)
            self.assertEqual((sr, x.shape[1]), (44100, 2))
            self.assertEqual(man["channels"], 2)


def _chain_stats(res: dict) -> str:
    return f"{res['link']} margin {res['margin_db']:.2f} amb {res['ambiguous']}"


class ClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audio, cls.man = sp.build_stereo_link_probe(REF, FAST, markers=False)
        cls.renders = {}
        cls.preds = {}

    def unit_render(self, name: str, unit: CompressorParams, link: str) -> np.ndarray:
        key = (name, link)
        if key not in self.renders:
            self.renders[key] = UniversalCompressor(dataclasses.replace(unit, stereo_link=link),
                                                    SR, 2).process(self.audio)[0]
        return self.renders[key]

    def predicted(self, name: str, ref: CompressorParams) -> dict:
        if name not in self.preds:
            self.preds[name] = sp.simulate_links(self.audio, self.man, ref, SR)
        return self.preds[name]

    def analyze(self, y: np.ndarray, ref_name: str, ref: CompressorParams) -> dict:
        return sp.analyze_aligned(sp.aligned_from_arrays(self.audio, y, SR), self.man, ref,
                                  self.predicted(ref_name, ref))

    def never_confidently_wrong(self, label: str, unit: CompressorParams, ref: CompressorParams,
                                must_be_right: bool = True) -> list:
        rows = []
        for truth in sp.CANDIDATES:
            res = self.analyze(self.unit_render(label, unit, truth), label, ref)
            rows.append((label, truth, res["link"], round(res["margin_db"], 2), res["ambiguous"]))
            if res["link"] != truth:
                self.assertTrue(res["ambiguous"], f"{label}: {truth} -> {res['link']} confidently "
                                                  f"({_chain_stats(res)}) errors {res['errors']}")
            elif must_be_right:
                self.assertEqual(res["link"], truth)
        return rows

    def test_each_link_is_detected_correlated_and_uncorrelated(self):
        rows = []
        for truth in sp.CANDIDATES:
            res = self.analyze(self.unit_render("matched", REF, truth), "matched", REF)
            cl = res["classification"]
            rows.append((truth, res["link"], cl["corr"]["best"], cl["uncorr"]["best"],
                         round(res["margin_db"], 2), round(cl["corr"]["margin_db"], 2),
                         round(cl["uncorr"]["margin_db"], 2)))
            self.assertEqual(res["link"], truth, f"{truth}: {res['errors']}")
            self.assertEqual(cl["corr"]["best"], truth, f"{truth} corr: {cl['corr']['errors']}")
            self.assertEqual(cl["uncorr"]["best"], truth, f"{truth} uncorr: {cl['uncorr']['errors']}")
            self.assertFalse(res["ambiguous"], f"{truth}: margin {res['margin_db']}")
            self.assertLess(res["errors"][truth], 0.15)
            self.assertGreater(res["confidence"], 0.5)
            self.assertLess(res["correlation_effect_db"], 0.3)
            self.assertLess(abs(res["offsets"][truth]), 0.15)       # matched reference: no offset
        print("stereo link confusion (truth, all, corr, uncorr, margins dB all/corr/uncorr):")
        for r in rows:
            print("  ", r)

    def test_reference_threshold_off_by_2_db(self):
        for d in (-2.0, 2.0):
            ref = dataclasses.replace(REF, threshold_db=REF.threshold_db + d)
            rows = self.never_confidently_wrong(f"thr {d:+g}", REF, ref)
            print("stereo, reference threshold", f"{d:+g} dB", [r[1:] for r in rows])

    def test_reference_ratio_3_for_a_4_to_1_unit(self):
        rows = self.never_confidently_wrong("ratio 3 vs 4", REF, dataclasses.replace(REF, ratio=3.0))
        print("stereo, reference ratio 3 vs unit 4", [r[1:] for r in rows])

    def test_detector_mismatch_rms_unit_peak_reference(self):
        unit = dataclasses.replace(REF, detector="rms", rms_window_ms=30.0)
        rows = self.never_confidently_wrong("rms30 unit / peak ref", unit, REF)
        print("stereo, RMS 30 ms unit vs peak reference", [r[1:] for r in rows])

    def test_feedback_topology_unit(self):
        fb = dataclasses.replace(REF, topology="feedback")
        rows = self.never_confidently_wrong("feedback", fb, fb)
        print("stereo, feedback unit and reference", [r[1:] for r in rows])
        # the reference is a feedforward fit of a feedback unit: right or flagged, never confident-wrong
        rows = self.never_confidently_wrong("feedback unit / ff ref", fb, REF, must_be_right=False)
        print("stereo, feedback unit vs feedforward reference", [r[1:] for r in rows])

    def test_offset_is_reported_and_removed(self):
        ref = dataclasses.replace(REF, threshold_db=REF.threshold_db + 2.0)
        res = self.analyze(self.unit_render("matched", REF, "max"), "thr +2", ref)
        self.assertEqual(res["link"], "max")
        # the reference threshold is 2 dB high: it predicts less GR, by about 0.75 * 2 dB
        self.assertLess(res["offsets"]["max"], -0.5)
        self.assertLess(res["errors"]["max"], res["classification"]["all"]["raw_errors"]["max"])

    def test_measured_gr_per_channel(self):
        res = self.analyze(self.unit_render("matched", REF, "independent"), "matched", REF)
        silent = [c for c in res["cells"] if c["silent"] and c["main"] == "L"][0]
        self.assertAlmostEqual(silent["gr_db"][0], 10.0, delta=0.4)
        self.assertAlmostEqual(silent["gr_db"][1], 0.0, delta=0.1)       # the pilot sees no GR
        res_max = self.analyze(self.unit_render("matched", REF, "max"), "matched", REF)
        silent = [c for c in res_max["cells"] if c["silent"] and c["main"] == "L"][0]
        self.assertAlmostEqual(silent["gr_db"][1], silent["gr_db"][0], delta=0.2)   # linked: same GR

    def test_silent_take_is_invalid(self):
        res = self.analyze(np.zeros_like(self.audio), "matched", REF)
        self.assertFalse(res["valid"])
        self.assertIsNone(res["link"])
        self.assertTrue(res["ambiguous"])
        self.assertIn("no signal", res["reasons"][0])
        json.dumps(res, allow_nan=False)

    def test_dead_second_channel_is_invalid(self):
        y = self.unit_render("matched", REF, "max").copy()
        y[:, 1] = 0.0
        res = self.analyze(y, "matched", REF)
        self.assertFalse(res["valid"])
        self.assertIn("R channel", res["reasons"][0])
        self.assertNotIn("L channel", res["reasons"][0])
        y = self.unit_render("matched", REF, "max").copy()
        y[:, 0] = 0.0
        res = self.analyze(y, "matched", REF)
        self.assertFalse(res["valid"])
        self.assertIn("L channel", res["reasons"][0])
        # noise instead of digital silence does not pass either
        y = np.random.default_rng(7).normal(0.0, 10 ** (-90 / 20), self.audio.shape)
        self.assertFalse(self.analyze(y, "matched", REF)["valid"])

    def wiring(self, y: np.ndarray) -> dict:
        return self.analyze(y, "matched", REF)

    def test_wiring_duplicated_channel_is_invalid(self):
        y = self.unit_render("matched", REF, "max").copy()
        y[:, 1] = y[:, 0]                                    # both recorded channels from the left input
        res = self.wiring(y)
        self.assertFalse(res["valid"])
        self.assertIsNone(res["link"])
        self.assertTrue(any(r.startswith("wiring:") for r in res["reasons"]), res["reasons"])
        self.assertIn("same source", res["reasons"][-1])
        json.dumps(res, allow_nan=False)

    def test_wiring_swapped_channels_are_invalid(self):
        y = self.unit_render("matched", REF, "max")[:, ::-1].copy()
        res = self.wiring(y)
        self.assertFalse(res["valid"])
        self.assertTrue(any(r.startswith("wiring:") for r in res["reasons"]), res["reasons"])
        # the uncorrelated-cell check alone sees it too: own tone below the other channel's tone
        meas = sp.measure_cells(sp.aligned_from_arrays(self.audio, y, SR), self.man)
        self.assertTrue(any("swapped" in w for w in meas["wiring"]), meas["wiring"])
        self.assertEqual(meas["missing"], [])

    def test_wiring_crosstalk_with_a_dead_channel_is_invalid(self):
        y = self.unit_render("matched", REF, "max").copy()
        rng = np.random.default_rng(3)
        y[:, 1] = 10 ** (-25 / 20) * y[:, 0] + rng.normal(0.0, 10 ** (-90 / 20), y.shape[0])
        res = self.wiring(y)
        self.assertFalse(res["valid"])
        self.assertTrue(res["reasons"][0].startswith("wiring:"), res["reasons"])
        self.assertIn("differ by", res["reasons"][0])
        # a healthy take with crosstalk at -60 dB stays valid
        y = self.unit_render("matched", REF, "max").copy()
        y[:, 1] += 10 ** (-60 / 20) * y[:, 0]
        y[:, 0] += 10 ** (-60 / 20) * y[:, 1]
        self.assertTrue(self.wiring(y)["valid"])

    def test_wiring_attenuated_channel_is_invalid_and_good_take_is_clean(self):
        y = self.unit_render("matched", REF, "max").copy()
        y[:, 1] *= 0.1
        res = self.wiring(y)
        self.assertFalse(res["valid"])
        self.assertIn("wiring", res["reasons"][0])
        good = self.wiring(self.unit_render("matched", REF, "max"))
        self.assertTrue(good["valid"])
        self.assertEqual(sp.measure_cells(sp.aligned_from_arrays(
            self.audio, self.unit_render("matched", REF, "max"), SR), self.man)["wiring"], [])

    def test_margin_threshold_is_max_of_floor_and_three_cell_se(self):
        res = self.analyze(self.unit_render("matched", REF, "mean"), "matched", REF)
        th = res["thresholds"]
        self.assertAlmostEqual(th["margin_threshold_db"], max(sp.MARGIN_FLOOR_DB, 3.0 * th["se_db"]), places=9)
        cells = [dict(c) for c in res["cells"]]
        preds = self.predicted("matched", REF)
        base = sp.classify(cells, preds)
        self.assertEqual(base["margin_threshold_db"], max(sp.MARGIN_FLOOR_DB, 3.0 * base["se_db"]))
        self.assertFalse(base["ambiguous"])
        for c in cells:                                      # noisy cells: SE 0.4 dB each
            c["gr_se_db"] = [0.4, 0.4]
        noisy = sp.classify(cells, preds)
        self.assertAlmostEqual(noisy["se_db"], 0.4, places=9)
        self.assertAlmostEqual(noisy["margin_threshold_db"], 1.2, places=9)
        self.assertTrue(noisy["ambiguous"])                  # margin 0.8 < 1.2: not told apart
        for c in cells:
            c["gr_se_db"] = [0.01, 0.01]
        self.assertEqual(sp.classify(cells, preds)["margin_threshold_db"], sp.MARGIN_FLOOR_DB)

    def test_cell_scatter_comes_from_a_noisy_take(self):
        y = self.unit_render("matched", REF, "max").copy()
        y += np.random.default_rng(5).normal(0.0, 10 ** (-45 / 20), y.shape)    # a noisy recording
        res = self.analyze(y, "matched", REF)
        self.assertTrue(res["valid"])
        quiet = self.analyze(self.unit_render("matched", REF, "max"), "matched", REF)
        self.assertGreater(res["thresholds"]["se_db"], quiet["thresholds"]["se_db"])
        print("stereo cell SE noisy / quiet:", round(res["thresholds"]["se_db"], 4),
              round(quiet["thresholds"]["se_db"], 4), "margin", round(res["margin_db"], 2),
              "threshold", round(res["thresholds"]["margin_threshold_db"], 3))

    def test_noise_and_latency_through_files(self):
        """Wav files with markers, latency and a noise floor; analyze_stereo_link and the CLI."""
        audio, man = sp.build_stereo_link_probe(REF, FAST, markers=True)
        y = UniversalCompressor(dataclasses.replace(REF, stereo_link="mean"), SR, 2).process(audio)[0]
        lag = int(LAT)
        rec = np.zeros_like(y)
        rec[lag:] = y[:y.shape[0] - lag]
        rec += np.random.default_rng(4).normal(0.0, 10 ** (-90 / 20), rec.shape)
        with tempfile.TemporaryDirectory() as td:
            wav, js, _ = sp.write_stereo_link_probe(td, REF, FAST)
            write_wav(Path(td) / "rec.wav", rec, SR)
            res = sp.analyze_stereo_link(wav, Path(td) / "rec.wav", REF, js)
            self.assertTrue(res["markers"]["found"])
            self.assertEqual(res["link"], "mean", res["errors"])
            mp = Path(td) / "model.json"
            save_params(REF, mp)
            out = Path(td) / "out"
            self.assertEqual(run_cli("analyze-stereo-link", str(wav), str(Path(td) / "rec.wav"),
                                     "--model", str(mp), "--out", str(out)), 0)
            self.assertEqual(json.loads((out / "stereo_link.json").read_text())["link"], "mean")
            write_wav(Path(td) / "silent.wav", np.zeros_like(rec), SR)
            self.assertEqual(run_cli("analyze-stereo-link", str(wav), str(Path(td) / "silent.wav"),
                                     "--model", str(mp), "--out", str(Path(td) / "o2")), 3)
            self.assertEqual(run_cli("make-probe", "stereo-link", "--model", str(mp),
                                     "--out", str(Path(td) / "p"), "--sr", "24000"), 0)

    def test_low_gr_warns(self):
        quiet = (self.audio * 10 ** (-20 / 20)).astype(np.float64)    # inside the 30 dB presence gate
        y = UniversalCompressor(dataclasses.replace(REF, stereo_link="max"), SR, 2).process(quiet)[0]
        res = sp.analyze_aligned(sp.aligned_from_arrays(self.audio, y, SR), self.man, REF,
                                 self.predicted("matched", REF))
        self.assertTrue(res["warnings"])


class SimulateTests(unittest.TestCase):
    def test_simulated_links(self):
        audio, man = sp.build_stereo_link_probe(REF, FAST, markers=False)
        pr = sp.simulate_links(audio, man, REF, SR)
        cells = [s for s in man["segments"] if s["kind"] == "stereo_cell"]
        i = next(k for k, c in enumerate(cells) if c["silent"] and c["main"] == "L")
        self.assertAlmostEqual(pr["max"][i, 0], 10.0, delta=0.3)
        self.assertAlmostEqual(pr["max"][i, 1], pr["max"][i, 0], delta=0.01)
        self.assertAlmostEqual(pr["independent"][i, 1], 0.0, delta=0.05)
        self.assertAlmostEqual(pr["sum"][i, 0], pr["max"][i, 0], delta=0.3)      # B is silent: sum = max
        # mean of one loud channel is 3.01 dB below max: 4:1 ratio -> 0.75 * 3.01 dB less GR
        self.assertAlmostEqual(pr["max"][i, 0] - pr["mean"][i, 0], 0.75 * 3.01, delta=0.2)
        j = next(k for k, c in enumerate(cells) if c["rel_db"] == 0.0 and c["main"] == "L")
        self.assertAlmostEqual(pr["sum"][j, 0] - pr["max"][j, 0], 0.75 * 6.02, delta=0.3)
        self.assertAlmostEqual(pr["mean"][j, 0], pr["max"][j, 0], delta=0.05)


class ClampTests(unittest.TestCase):
    def test_predicted_gr_follows_the_clamped_level(self):
        from complens.dynamics_probe import LevelPlanner
        hot = dataclasses.replace(REF, threshold_db=-6.0)
        _, man = sp.build_stereo_link_probe(hot, sp.StereoLinkConfig(sample_rate=SR))
        pl = LevelPlanner(hot, SR, 1000.0, channels=1)
        self.assertAlmostEqual(man["plan"]["reference_level_db"], -4.0)
        self.assertAlmostEqual(man["plan"]["predicted_gr_db"], pl.gr_at(-4.0), places=2)
        self.assertLess(man["plan"]["predicted_gr_db"], 9.0)
        self.assertTrue(man["plan"]["warnings"])


if __name__ == "__main__":
    unittest.main()
