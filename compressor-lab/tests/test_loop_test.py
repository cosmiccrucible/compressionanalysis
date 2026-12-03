"""Tests for the loop test signal and analysis (unittest, numpy only)."""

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

from complens.audio import read_wav, write_wav  # noqa: E402
from complens.cli import main as cli_main  # noqa: E402
from complens.loop_test import analyze_loop, build_loop_signal, write_loop_signal  # noqa: E402

SR = 48000
KEYS = {"version", "sample_rate", "latency_samples", "latency_ms", "drift_ppm",
        "marker_ncc", "played_rms_db", "recorded_rms_db", "loop_gain_db",
        "noise_floor_db", "peak_db", "headroom_db", "clipped", "snr_db",
        "verdict", "reasons"}


def simulate(audio, delay=1234, early=0, gain_db=-2.0, noise_db=-90.0, tail_s=1.0, seed=1):
    x = audio[:, 0].astype(np.float64) * 10.0 ** (gain_db / 20.0)
    lead = delay + early
    n = lead + x.size + int(tail_s * SR)
    out = np.zeros(n)
    out[lead:lead + x.size] = x
    rng = np.random.default_rng(seed)
    out += rng.standard_normal(n) * 10.0 ** (noise_db / 20.0)
    return out[:, None]


class LoopTestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audio, cls.man = build_loop_signal(SR)

    def test_signal_and_manifest(self):
        lt = self.man["loop_test"]
        self.assertEqual(self.man["kind"], "complens_loop_test")
        self.assertEqual(self.audio.shape[1], 1)
        self.assertEqual(self.audio.dtype, np.float32)
        a = int(round((lt["tone_start"] + 1.0) * SR))
        seg = self.audio[a:a + SR, 0].astype(np.float64)
        rms_db = 20 * np.log10(np.sqrt(np.mean(seg ** 2)))
        self.assertAlmostEqual(rms_db, -18.0, delta=0.05)
        s = int(round(lt["silence_start"] * SR))
        self.assertAlmostEqual(lt["silence_start"], lt["tone_start"] + lt["tone_duration"], places=6)
        self.assertEqual(float(np.max(np.abs(self.audio[s + 100:s + 1000]))), 0.0)

    def check(self, rec, **kw):
        return analyze_loop(self.audio, rec, self.man, SR, **kw)

    def test_ok_delay(self):
        r = self.check(simulate(self.audio, delay=1234, gain_db=-2.0))
        self.assertEqual(set(r), KEYS)
        self.assertLessEqual(abs(r["latency_samples"] - 1234), 1)
        self.assertAlmostEqual(r["loop_gain_db"], -2.0, delta=0.05)
        self.assertAlmostEqual(r["noise_floor_db"], -90.0, delta=2.0)
        self.assertEqual(r["verdict"], "ok", r["reasons"])
        self.assertFalse(r["clipped"])
        self.assertAlmostEqual(r["snr_db"], r["recorded_rms_db"] - r["noise_floor_db"], places=2)

    def test_early_start(self):
        r = self.check(simulate(self.audio, delay=1234, early=int(0.25 * SR), gain_db=-2.0))
        self.assertLessEqual(abs(r["latency_samples"] - (1234 + int(0.25 * SR))), 1)
        self.assertAlmostEqual(r["loop_gain_db"], -2.0, delta=0.05)
        self.assertEqual(r["verdict"], "ok", r["reasons"])

    def test_gain_minus3_exact(self):
        r = self.check(simulate(self.audio, gain_db=-3.0))
        self.assertAlmostEqual(r["loop_gain_db"], -3.0, delta=0.05)

    def test_stereo_channel(self):
        mono = simulate(self.audio, gain_db=-2.0)
        st = np.concatenate([np.zeros_like(mono), mono], axis=1)
        r = self.check(st, channel=1)
        self.assertAlmostEqual(r["loop_gain_db"], -2.0, delta=0.05)

    def test_warn_gain(self):
        r = self.check(simulate(self.audio, gain_db=-6.0))
        self.assertEqual(r["verdict"], "warn")
        self.assertTrue(any("not unity" in s for s in r["reasons"]))

    def test_clipped_fail(self):
        rec = np.clip(simulate(self.audio, gain_db=0.0) * 8.0, -1.0, 1.0)
        r = self.check(rec)
        self.assertTrue(r["clipped"])
        self.assertEqual(r["verdict"], "fail")

    def test_no_markers_fail(self):
        rng = np.random.default_rng(3)
        rec = (rng.standard_normal((self.audio.shape[0], 1)) * 1e-4)
        r = self.check(rec)
        self.assertEqual(r["verdict"], "fail")
        self.assertEqual(set(r), KEYS)
        self.assertIsNone(r["latency_samples"])

    def test_drift(self):
        rec = simulate(self.audio, gain_db=-2.0, noise_db=-90.0)[:, 0]
        n = rec.size
        pos = np.arange(n) / (1.0 + 100e-6)   # recording holds more samples than played
        pos = pos[pos <= n - 1]
        out = np.interp(pos, np.arange(n), rec)[:, None]
        r = self.check(out)
        self.assertAlmostEqual(r["drift_ppm"], 100.0, delta=10.0)
        self.assertTrue(any("drift" in s for s in r["reasons"]))
        self.assertEqual(r["verdict"], "warn")

    def test_cli_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            rc = cli_main(["make-loop-test", "--out", str(d), "--sr", "48000", "--level-db", "-18"])
            self.assertEqual(rc, 0)
            self.assertTrue((d / "loop.wav").exists() and (d / "loop.json").exists())
            x, sr = read_wav(d / "loop.wav")
            self.assertEqual(sr, SR)
            rec = np.zeros((x.shape[0] + 3000, 2))
            rec[777:777 + x.shape[0], 0] = x[:, 0] * 0.8
            write_wav(d / "rec.wav", rec, SR)
            rc = cli_main(["analyze-loop", str(d / "loop.wav"), str(d / "rec.wav"),
                           "--out", str(d / "res.json")])
            self.assertEqual(rc, 0)
            res = json.loads((d / "res.json").read_text(encoding="utf-8"))
            self.assertEqual(set(res), KEYS)
            self.assertLessEqual(abs(res["latency_samples"] - 777), 1)
            # a dead recording fails with exit code 2
            write_wav(d / "dead.wav", np.zeros((x.shape[0], 1)), SR)
            rc = cli_main(["analyze-loop", str(d / "loop.wav"), str(d / "dead.wav"),
                           "--out", str(d / "dead.json")])
            self.assertEqual(rc, 2)

    def test_write_loop_signal_paths(self):
        with tempfile.TemporaryDirectory() as d:
            wav, js = write_loop_signal(d)
            self.assertEqual(wav.name, "loop.wav")
            self.assertEqual(json.loads(js.read_text())["kind"], "complens_loop_test")


if __name__ == "__main__":
    unittest.main()
