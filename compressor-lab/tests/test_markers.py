"""Tests for the alignment markers (unittest, numpy only)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from complens.analysis import analyze_capture  # noqa: E402
from complens.audio import read_wav, write_wav  # noqa: E402
from complens.cli import main as cli_main  # noqa: E402
from complens.dynamics import analyze_dynamics  # noqa: E402
from complens.dynamics_probe import build_dynamics_probe, write_dynamics_probe  # noqa: E402
from complens.markers import add_markers, click_template, find_markers  # noqa: E402
from complens.model import CompressorParams, UniversalCompressor  # noqa: E402
from complens.signals import ProbeConfig, build_probe, write_probe  # noqa: E402

from test_dynamics import base_params, short_config  # noqa: E402

SR = 48000


def tiny_config() -> ProbeConfig:
    return ProbeConfig(
        channels=1, static_levels_db=(-48.0, -36.0, -24.0, -12.0, -4.0), static_step_s=0.5,
        static_gap_s=0.1, knee_levels_db=(-30.0, -24.0, -18.0, -12.0), knee_step_s=0.3,
        knee_gap_s=0.1, release_tail_s=1.0, burst_gap_s=0.5, sc_freqs_hz=(1000.0,),
        dist_levels_db=(-12.0,), include_hysteresis_sweep=False, include_program_noise=False)


def stretch(x: np.ndarray, ppm: float, delay: float) -> np.ndarray:
    """Recording that runs late: y[n] = x[(n - delay) / (1 + ppm*1e-6)]."""
    a = ppm * 1e-6
    n = int(x.shape[0] * (1.0 + a)) + int(delay) + 10
    t = (np.arange(n) - delay) / (1.0 + a)
    return np.stack([np.interp(t, np.arange(x.shape[0]), x[:, c], left=0.0, right=0.0)
                     for c in range(x.shape[1])], axis=1)


class MarkerSignalTests(unittest.TestCase):
    def test_click_shape(self):
        c = click_template(SR)
        self.assertEqual(c.size % 2, 1)
        self.assertAlmostEqual(float(np.max(np.abs(c))), 10 ** (-30.0 / 20.0), places=6)
        self.assertEqual(int(np.argmax(np.abs(c))), (c.size - 1) // 2)
        self.assertLess(abs(float(np.sum(c))) / float(np.sum(np.abs(c))), 0.02)  # ~no DC

    def test_default_probe_is_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            _, jp = write_probe(d, tiny_config())
            man = json.loads(Path(jp).read_text())
            self.assertNotIn("markers", man)
            _, ref = build_probe(tiny_config())
            self.assertEqual(man["duration"], ref["duration"])
            self.assertFalse(any(s["kind"] == "align_marker" for s in man["segments"]))

    def test_manifest_shift_and_duration(self):
        a, m = build_probe(tiny_config())
        b, mm = add_markers(a, m, SR)
        pre = mm["markers"]["prefix_samples"]
        orig = [s for s in mm["segments"] if s["kind"] != "align_marker"]
        self.assertEqual(len(orig), len(m["segments"]))
        for s0, s1 in zip(m["segments"], orig):
            self.assertEqual(round(s1["start"] * SR), round(s0["start"] * SR) + pre)
            self.assertEqual(round(s1["duration"] * SR), round(s0["duration"] * SR))
        np.testing.assert_array_equal(b[pre:pre + a.shape[0]], a)
        self.assertEqual(b.shape[0], mm["markers"]["end"]["samples"][1] + round(0.5 * SR))
        self.assertAlmostEqual(mm["duration"], b.shape[0] / SR, places=5)
        self.assertEqual(len([s for s in mm["segments"] if s["kind"] == "align_marker"]), 4)
        # the input manifest is untouched
        self.assertNotIn("markers", m)
        # clicks sit at the recorded centres, at -30 dBFS, on every channel
        for c in mm["markers"]["start"]["samples"] + mm["markers"]["end"]["samples"]:
            self.assertAlmostEqual(float(abs(b[c, 0])), 10 ** (-30 / 20), places=5)
        # everything outside the clicks and the content is digital silence
        mask = np.ones(b.shape[0], bool)
        mask[pre:pre + a.shape[0]] = False
        for c in mm["markers"]["start"]["samples"] + mm["markers"]["end"]["samples"]:
            mask[c - 30:c + 31] = False
        self.assertEqual(float(np.max(np.abs(b[mask]))), 0.0)

    def test_stereo_dynamics_and_manifestless(self):
        x = np.sin(np.arange(SR) * 0.1)[:, None] * 0.1
        x = np.repeat(x, 2, axis=1).astype(np.float32)
        y, man = add_markers(x, None, SR)
        self.assertEqual(y.dtype, np.float32)
        self.assertEqual(man["kind"], "complens_calibration")
        self.assertEqual(man["segments"][2]["kind"], "content")
        c = man["markers"]["start"]["samples"][0]
        self.assertEqual(float(y[c, 0]), float(y[c, 1]))
        da, dm = build_dynamics_probe(short_config())
        db_, dmm = add_markers(da, dm, SR)
        self.assertEqual(db_.dtype, np.float32)
        self.assertEqual(dmm["kind"], "complens_dynamics_probe")


class FindMarkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        a, m = build_probe(tiny_config())
        cls.audio, cls.man = add_markers(a, m, SR)

    def test_latency_and_drift(self):
        for ppm in (50.0, -20.0, 0.0):
            for delay in (123.4, 0.0):
                r = stretch(self.audio, ppm, delay)
                f = find_markers(r * 0.5, self.man, SR)
                self.assertTrue(f["found"])
                a = ppm * 1e-6
                s = float(np.mean(self.man["markers"]["start"]["samples"]))
                e = float(np.mean(self.man["markers"]["end"]["samples"]))
                self.assertAlmostEqual(f["latency_start_samples"], delay + a * s, delta=0.2)
                self.assertAlmostEqual(f["latency_end_samples"], delay + a * e, delta=0.2)
                self.assertAlmostEqual(f["drift_ppm"], ppm, delta=2.0)

    def test_polarity_and_noise(self):
        rng = np.random.default_rng(1)
        r = -stretch(self.audio, 10.0, 77.0)
        r = r + rng.standard_normal(r.shape) * 1e-3
        f = find_markers(r, self.man, SR)
        self.assertTrue(f["found"])
        # 10 ppm stretch moves the start clicks by a further ~0.25 samples
        expected = 77.0 + 10e-6 * float(np.mean(self.man["markers"]["start"]["samples"]))
        self.assertAlmostEqual(f["latency_start_samples"], expected, delta=0.2)

    def test_missing_markers(self):
        f = find_markers(np.zeros((self.audio.shape[0], 1)), self.man, SR)
        self.assertFalse(f["found"])
        rng = np.random.default_rng(2)
        f = find_markers(rng.standard_normal((self.audio.shape[0], 1)) * 0.1, self.man, SR)
        self.assertFalse(f["found"])
        # recording that stops before the end markers
        pre = self.man["markers"]["prefix_samples"]
        f = find_markers(self.audio[:pre + 1000], self.man, SR)
        self.assertFalse(f["found"])
        self.assertIsNotNone(f["start"])
        with self.assertRaises(ValueError):
            find_markers(self.audio, {"segments": []}, SR)

    def test_drift_warning(self):
        f = find_markers(stretch(self.audio, 50.0, 10.0), self.man, SR)
        self.assertTrue(any("drift" in w for w in f["warnings"]))
        f = find_markers(self.audio, self.man, SR)
        self.assertEqual(f["warnings"], [])

    def test_cli_check_markers(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            write_probe(d, tiny_config(), markers=True)
            probe, sr = read_wav(d / "probe.wav")
            write_wav(d / "rec.wav", stretch(probe, 5.0, 200.0), sr)
            self.assertEqual(cli_main(["check-markers", str(d / "probe.wav"), str(d / "rec.wav"),
                                       "--out", str(d / "m.json")]), 0)
            m = json.loads((d / "m.json").read_text())
            self.assertAlmostEqual(m["latency_start_samples"], 200.0, delta=0.5)
            write_wav(d / "silent.wav", np.zeros_like(probe), sr)
            self.assertEqual(cli_main(["check-markers", str(d / "probe.wav"),
                                       str(d / "silent.wav")]), 1)
            # a probe without markers is an error, not a crash
            write_probe(d / "plain", tiny_config())
            self.assertEqual(cli_main(["check-markers", str(d / "plain" / "probe.wav"),
                                       str(d / "rec.wav")]), 2)


class AnalysisInvarianceTests(unittest.TestCase):
    def test_capture_same_with_and_without_markers(self):
        p = CompressorParams(threshold_db=-24.0, ratio=4.0, knee_db=6.0, detector="peak",
                             attack_ms=1.0, release_ms=80.0)
        out = {}
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for tag, mk in (("plain", False), ("marked", True)):
                w, j = write_probe(d / tag, tiny_config(), markers=mk)
                x, sr = read_wav(w)
                y, _ = UniversalCompressor(p, sr, 1).process(x)
                y = np.concatenate([np.zeros((321, 1)), y])
                write_wav(d / tag / "proc.wav", y, sr)
                r = analyze_capture(w, d / tag / "proc.wav", j, validate=False)
                out[tag] = r
        a, b = out["plain"], out["marked"]
        self.assertNotIn("markers", a)
        self.assertTrue(b["markers"]["found"])
        # the -30 dBFS click sits below this compressor's threshold, so the
        # absolute latency is accurate; start and end agree (no drift)
        self.assertAlmostEqual(b["markers"]["latency_start_samples"], 321.0, delta=0.5)
        self.assertAlmostEqual(b["markers"]["latency_start_samples"],
                               b["markers"]["latency_end_samples"], delta=0.2)
        self.assertAlmostEqual(b["markers"]["drift_ppm"], 0.0, delta=2.0)
        self.assertAlmostEqual(a["source"]["alignment"]["delay_samples"],
                               b["source"]["alignment"]["delay_samples"], delta=0.05)
        for k in ("threshold_db", "ratio", "knee_db", "attack_ms", "release_ms", "makeup_db"):
            self.assertAlmostEqual(a["summary"][k], b["summary"][k], delta=1e-3, msg=k)

    def test_dynamics_same_with_and_without_markers(self):
        p = base_params()
        out = {}
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for tag, mk in (("plain", False), ("marked", True)):
                w, j, _ = write_dynamics_probe(d / tag, short_config(), None, markers=mk)
                x, sr = read_wav(w)
                y, _ = UniversalCompressor(p, sr, 1).process(x)
                y = np.concatenate([np.zeros((500, 1)), y])
                write_wav(d / tag / "proc.wav", y, sr)
                out[tag] = analyze_dynamics(w, d / tag / "proc.wav", j)
        a, b = out["plain"], out["marked"]
        self.assertNotIn("markers", a)
        self.assertTrue(b["markers"]["found"])
        self.assertEqual(a["alignment"]["delay_used_samples"], b["alignment"]["delay_used_samples"])
        self.assertEqual(len(a["cells"]), len(b["cells"]))
        for ca, cb in zip(a["cells"], b["cells"]):
            for k in ("peak_gr_db", "end_gr_db", "t50_ms", "t90_ms"):
                u, v = ca.get(k), cb.get(k)
                if u is None or v is None:
                    self.assertEqual(u, v, (ca["cell"], k))
                else:
                    self.assertAlmostEqual(u, v, delta=1e-3, msg=(ca["cell"], k))


if __name__ == "__main__":
    unittest.main()
