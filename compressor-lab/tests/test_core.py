import math
import re
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from complens.audio import estimate_delay, read_wav, shift_signal, write_wav
from complens.export import generate_cpp_header, generate_network_xml, generate_snex_header
from complens.fit import (_predict_static, _simulate_release, fit_auto_release,
                          fit_multiexp, fit_ratio_curve, fit_static_curve)
from complens.model import CompressorParams, UniversalCompressor
from complens.profiles import get_profile
from complens.signals import ProbeConfig, build_probe


class AudioTests(unittest.TestCase):
    def test_wav_roundtrip(self):
        sr = 48000
        rng = np.random.default_rng(3)
        x = rng.standard_normal((sr, 2)).astype(np.float64) * 0.1
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.wav"
            write_wav(p, x, sr)
            y, sr2 = read_wav(p)
            self.assertEqual(sr2, sr)
            self.assertEqual(y.shape, x.shape)
            self.assertLess(float(np.max(np.abs(x - y))), 1e-5)

    def test_delay_estimation(self):
        sr = 48000
        rng = np.random.default_rng(4)
        x = rng.standard_normal(sr * 2)
        for delay in (0.0, 17.0, -23.0, 101.25):
            y = shift_signal(x, delay)
            a = estimate_delay(x, y, sr, max_delay_s=0.5)
            self.assertAlmostEqual(a.delay_samples, delay, delta=1.0)

    def test_delay_estimation_with_start_offset(self):
        # Regression: a search window starting at start_s > 0 used to add the
        # window offset instead of subtracting it.
        sr = 48000
        rng = np.random.default_rng(5)
        x = rng.standard_normal(sr * 8)
        for delay in (0.0, 37.0, -25.0, 480.0):
            y = shift_signal(x, delay)
            for start_s in (2.0, 5.0):
                a = estimate_delay(x, y, sr, max_delay_s=0.1, search_s=1.0,
                                   start_s=start_s)
                self.assertAlmostEqual(a.delay_samples, delay, delta=1.0)
                self.assertGreater(a.confidence, 0.9)


class ProbeTests(unittest.TestCase):
    def test_mono_probe_has_no_stereo_segments(self):
        cfg = ProbeConfig(
            channels=1,
            static_levels_db=(-30.0, 0.0),
            static_step_s=0.05,
            static_gap_s=0.01,
            knee_levels_db=(-10.0,),
            knee_step_s=0.05,
            knee_gap_s=0.01,
            release_tail_s=0.05,
            burst_gap_s=0.01,
            sc_freqs_hz=(1000.0,),
            dist_levels_db=(-12.0,),
            include_hysteresis_sweep=False,
            include_program_noise=False,
        )
        x, manifest = build_probe(cfg)
        self.assertEqual(x.shape[1], 1)
        kinds = {s["kind"] for s in manifest["segments"]}
        self.assertNotIn("stereo_link", kinds)
        self.assertNotIn("stereo_noise", kinds)


class FitTests(unittest.TestCase):
    def test_static_feedforward(self):
        x = np.arange(-60.0, 1.0, 3.0)
        y = _predict_static(x, "feedforward", -20.0, 4.0, 6.0, 1.5)
        fit = fit_static_curve(x, y, "feedforward")
        self.assertAlmostEqual(fit["threshold_db"], -20.0, delta=0.6)
        self.assertAlmostEqual(fit["ratio"], 4.0, delta=0.35)
        self.assertAlmostEqual(fit["knee_db"], 6.0, delta=0.6)
        self.assertAlmostEqual(fit["makeup_db"], 1.5, delta=0.2)
        self.assertLess(fit["rmse_db"], 0.05)

    def test_static_feedback_curve_is_fitted(self):
        x = np.arange(-60.0, 1.0, 3.0)
        y = _predict_static(x, "feedback", -20.0, 4.0, 0.0, 0.0)
        ff = fit_static_curve(x, y, "feedforward")
        fb = fit_static_curve(x, y, "feedback")
        # A feedback curve can be approximated by a feed-forward soft-knee
        # curve, so static-only topology identification is not unique. Both
        # fits should at least reproduce the measured curve.
        self.assertLess(fb["rmse_db"], 0.1)
        self.assertLess(ff["rmse_db"], 0.1)

    def test_multiexp_single(self):
        t = np.linspace(0.0, 2.0, 2000)
        y = 12.0 * np.exp(-t / 0.12)
        fit = fit_multiexp(t, y, max_terms=2)
        self.assertTrue(fit["taus_ms"])
        self.assertAlmostEqual(fit["taus_ms"][0], 120.0, delta=25.0)

    def test_auto_release_fit_recovers_states(self):
        t = np.linspace(0.0, 4.0, 400)
        truth = {"fast": 150.0, "slow": 900.0, "depth": 0.8, "memory": 700.0, "curve": 1.0}
        curves = []
        for burst, gr0 in ((50, 8.0), (500, 16.0), (2000, 20.0)):
            y = _simulate_release(t, gr0, truth["fast"], truth["slow"],
                                  truth["depth"], truth["memory"], truth["curve"])
            curves.append({"t_s": t.tolist(), "gr_db": y.tolist(), "burst_ms": burst})
        fit = fit_auto_release(curves)
        self.assertTrue(fit["usable"])
        self.assertAlmostEqual(fit["fast_ms"], truth["fast"], delta=truth["fast"] * 0.5)
        self.assertAlmostEqual(fit["slow_ms"], truth["slow"], delta=truth["slow"] * 0.6)

    def test_local_ratio_curve_is_monotone(self):
        x = np.arange(-60.0, 1.0, 1.0)
        y = _predict_static(x, "feedforward", -24.0, 4.0, 10.0, 0.0)
        fit = fit_ratio_curve(x, y, points=25)
        self.assertTrue(fit["usable"])
        self.assertLess(fit["rmse_db"], 0.25)
        gr = np.asarray([p[1] for p in fit["gr"]])
        self.assertTrue(np.all(np.diff(gr) >= -1e-6))


class ModelTests(unittest.TestCase):
    def test_static_offsets(self):
        p = CompressorParams(topology="feedforward", detector="rms", threshold_db=-20.0,
                             ratio=4.0, knee_db=0.0, attack_ms=1.0, release_ms=50.0)
        m = UniversalCompressor(p, 48000, 1)
        out, gr = m.process_static(-40.0, seconds=1.0)
        self.assertAlmostEqual(out, -40.0, delta=0.2)
        self.assertAlmostEqual(gr, 0.0, delta=0.1)
        out, gr = m.process_static(-10.0, seconds=1.0)
        self.assertGreater(gr, 5.0)

    def test_feedback_stable(self):
        p = CompressorParams(topology="feedback", detector="rms", threshold_db=-24.0,
                             ratio=8.0, knee_db=0.0, attack_ms=2.0, release_ms=100.0)
        m = UniversalCompressor(p, 48000, 1)
        out, gr = m.process_static(-6.0, seconds=1.0)
        self.assertTrue(math.isfinite(out))
        self.assertGreater(gr, 5.0)
        self.assertLess(gr, 40.0)

    def test_auto_makeup_can_raise_output_with_reduction(self):
        base = CompressorParams(topology="feedforward", detector="rms",
                                threshold_db=-20.0, ratio=4.0, knee_db=0.0,
                                attack_ms=1.0, release_ms=100.0, makeup_db=0.0)
        auto = CompressorParams(topology="feedforward", detector="rms",
                                threshold_db=-20.0, ratio=4.0, knee_db=0.0,
                                attack_ms=1.0, release_ms=100.0, makeup_db=0.0,
                                auto_makeup=2.0)
        b = UniversalCompressor(base, 48000, 1).process_static(-6.0, seconds=1.0)[0]
        a = UniversalCompressor(auto, 48000, 1).process_static(-6.0, seconds=1.0)[0]
        self.assertGreater(a, b + 3.0)

    def test_dual_release_has_two_stages(self):
        p = CompressorParams(topology="feedforward", detector="peak",
                             threshold_db=-20.0, ratio=4.0, knee_db=0.0,
                             attack_ms=1.0, release_mode="dual",
                             release_fast_ms=50.0, release_slow_ms=1000.0,
                             release_fast_fraction=0.6)
        m = UniversalCompressor(p, 48000, 1)
        sr = 48000
        x = np.zeros(sr * 3)
        n = int(0.5 * sr)
        t = np.arange(n) / sr
        x[int(0.05 * sr):int(0.05 * sr) + n] = np.sin(2 * np.pi * 1000 * t) * 0.5
        y, gr = m.process(x[:, None], record_gr=True)
        early = float(gr[int(0.6 * sr), 0])
        late = float(gr[int(1.8 * sr), 0])
        self.assertGreater(early, late)
        self.assertGreater(late, 0.2)

    def test_auto_release_tracks_programme(self):
        base = dict(topology="feedforward", detector="rms", threshold_db=-20.0,
                    ratio=4.0, knee_db=0.0, attack_ms=2.0)
        auto = CompressorParams(release_mode="auto", release_fast_ms=60.0,
                                release_slow_ms=1200.0, release_memory_ms=800.0,
                                release_auto_depth=1.0, **base)
        single = CompressorParams(release_mode="single", release_ms=1200.0, **base)
        sr = 48000
        x = np.zeros(sr * 4)
        n = int(0.8 * sr)
        t = np.arange(n) / sr
        x[int(0.05 * sr):int(0.05 * sr) + n] = np.sin(2 * np.pi * 1000 * t) * 0.5
        _, ga = UniversalCompressor(auto, sr, 1).process(x[:, None], record_gr=True)
        _, gs = UniversalCompressor(single, sr, 1).process(x[:, None], record_gr=True)
        early_a = float(ga[int(1.0 * sr), 0])
        early_s = float(gs[int(1.0 * sr), 0])
        late_a = float(ga[int(2.5 * sr), 0])
        self.assertTrue(math.isfinite(early_a))
        self.assertGreater(abs(early_a - early_s), 0.5)
        self.assertGreater(early_a, late_a)


class ExportTests(unittest.TestCase):
    def test_export_text(self):
        p = CompressorParams(threshold_db=-20.0, ratio=4.0, knee_db=6.0,
                             attack_ms=5.0, release_ms=120.0, makeup_db=1.0,
                             curve=[[0.0, 0.0], [4.0, 2.0], [12.0, 8.0]])
        cpp = generate_cpp_header(p)
        snex = generate_snex_header(p)
        xml = generate_network_xml(p)
        self.assertIn("class UniversalCompressor", cpp)
        self.assertIn("struct universal_compressor", snex)
        self.assertEqual(snex.count("float over ="), 1)
        root = ET.fromstring(xml)
        self.assertEqual(root.tag, "Network")
        self.assertEqual(root.attrib["ID"], "universal_compressor")
        # HISE requires the root container ID to match the network, and the
        # child node IDs to be unique.
        chain = root.find("Node")
        self.assertEqual(chain.attrib["ID"], "universal_compressor")
        snex_node = root.find(".//Node[@FactoryPath='core.snex_node']")
        self.assertIsNotNone(snex_node)
        self.assertNotEqual(snex_node.attrib["ID"], chain.attrib["ID"])

        p2 = CompressorParams(detector="rms", topology="feedback", stereo_link="independent")
        xml2 = generate_network_xml(p2)
        values = {el.attrib["ID"]: el.attrib["Value"] for el in ET.fromstring(xml2).findall(".//Parameter")}
        self.assertEqual(values["Detector"], "1")
        self.assertEqual(values["Topology"], "1")
        self.assertEqual(values["Stereo Link"], "2")

    def test_auto_release_export(self):
        p = CompressorParams(release_mode="auto", release_fast_ms=70.0,
                             release_slow_ms=900.0, release_memory_ms=1200.0,
                             release_auto_depth=0.8, release_auto_curve=1.2,
                             curve=[[0.0, 0.0], [6.0, 3.0], [20.0, 12.0]])
        cpp = generate_cpp_header(p)
        snex = generate_snex_header(p)
        self.assertIn("releaseAuto = 1", cpp)
        self.assertIn("releaseMemoryMs", cpp)
        self.assertIn("releaseAuto = 1", snex)
        self.assertIn("mem0", snex)
        # HISE's static wrapper calls these even for an effect node.
        self.assertIn("handleHiseEvent", snex)
        self.assertIn("processFrame", snex)
        self.assertEqual(cpp.count("{") - cpp.count("}"), 0)
        self.assertEqual(snex.count("{") - snex.count("}"), 0)
        # No duplicated generated declarations in the SNEX header.
        self.assertEqual(snex.count("float over ="), 1)
        self.assertEqual(snex.count("float releaseMemoryCoeff"), 1)
        xml = generate_network_xml(p)
        self.assertEqual(ET.fromstring(xml).tag, "Network")

    def test_cpp_float_literals_and_fields(self):
        # A generated C++ header must contain only valid float literals and
        # the fields the runtime actually uses. "0f" / "1f" and a missing
        # outputGainDb both failed to compile in MSVC before this test existed.
        p = CompressorParams(threshold_db=-20.0, ratio=4.0, knee_db=6.0,
                             attack_ms=5.0, release_ms=120.0, makeup_db=1.0,
                             output_gain_db=-2.0,
                             curve=[[0.0, 0.0], [6.0, 3.0], [20.0, 12.0]])
        cpp = generate_cpp_header(p)
        snex = generate_snex_header(p)
        self.assertIn("float outputGainDb", cpp)
        for text, name in ((cpp, "cpp"), (snex, "snex")):
            tokens = re.findall(
                r"(?<![\w.])[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?f", text)
            bad = [t for t in tokens if "." not in t and "e" not in t.lower()]
            self.assertEqual(bad, [], f"{name} has invalid float literals: {bad}")

    def test_la2a_profile(self):
        p = CompressorParams(threshold_db=-20.0, ratio=4.0, attack_ms=5.0, release_ms=120.0)
        specs = get_profile("la2a", p)
        self.assertEqual([s.id for s in specs],
                         ["Input Drive", "Peak Reduction", "Output Gain", "GR Distortion",
                          "Analogue Stereo"])
        xml = generate_network_xml(p, profile="la2a")
        root = ET.fromstring(xml)
        params = root.findall(".//Parameter")
        self.assertEqual(len(params), 5)   # Revisions 8 / 9: GR Distortion, Analogue Stereo are appended
        snex = generate_snex_header(p, profile="la2a")
        self.assertIn("P == 0", snex)
        self.assertIn("inputGainDb", snex)
        cpp = generate_cpp_header(p, profile="la2a")
        self.assertIn("switch (index)", cpp)
        self.assertIn("case 0: setInputGainDb", cpp)


if __name__ == "__main__":
    unittest.main()
