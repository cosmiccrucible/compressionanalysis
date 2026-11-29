"""Round trip of the short attack probe: build, render through the model with a known
attack, add latency and noise, split-session, analyze-attack (unittest, numpy only)."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from complens.attack_probe import AttackConfig, build_attack_probe, plan_levels, write_attack_probe  # noqa: E402
from complens.audio import write_wav  # noqa: E402
from complens.cli import main as cli_main  # noqa: E402
from complens.model import CompressorParams, UniversalCompressor, save_params  # noqa: E402

SR = 48000
LAT = 137.4
BASE = CompressorParams(threshold_db=-29.0, ratio=6.5, knee_db=0.0, detector="peak",
                        release_ms=100.0, release_mode="single")


def run_cli(*argv: str) -> int:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return cli_main(list(argv))


def impair(y: np.ndarray, lat: float = LAT, seed: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = y.shape[0] + 3 * SR
    t = np.arange(n) - lat
    z = np.interp(t, np.arange(y.shape[0]), y[:, 0], left=0.0, right=0.0)
    z += 10 ** (-85 / 20) * rng.standard_normal(n)
    return z[:, None]


class AttackProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.probe_dir = cls.dir / "01_attack"
        _, cls.man_path, cls.man = write_attack_probe(cls.probe_dir, BASE)
        cls.audio_wav = cls.probe_dir / "probe.wav"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_plan_and_manifest(self):
        plan = self.man["plan"]
        self.assertLess(plan["bed_db"], BASE.threshold_db - 10.0)
        for lv in plan["levels"]:
            self.assertLessEqual(lv["level_db"], -4.0)
            self.assertAlmostEqual(lv["predicted_gr_db"], lv["depth_db"], delta=0.05)
        kinds = [s["kind"] for s in self.man["segments"]]
        self.assertEqual(kinds.count("attack_burst"), 12)
        self.assertEqual(kinds.count("static_step"), 4)
        self.assertEqual(kinds.count("align_marker"), 4)
        self.assertTrue(55.0 < self.man["duration"] < 90.0, self.man["duration"])
        # every burst is followed by >= 2.5 s of bed
        segs = self.man["segments"]
        for i, s in enumerate(segs):
            if s["kind"] == "attack_burst":
                self.assertEqual(segs[i + 1]["kind"], "recovery")
                self.assertGreaterEqual(segs[i + 1]["duration"], 2.5)
        self.assertLess(self.man["peak_dbfs"], -1.0)

    def render_and_analyze(self, attack_ms: float, name: str):
        params = replace(BASE, attack_ms=attack_ms)
        probe_audio, _ = __import__("complens.audio", fromlist=["read_wav"]).read_wav(self.audio_wav)
        y, _ = UniversalCompressor(params, SR, 1).process(probe_audio)
        rec = impair(y)
        sess = self.dir / name
        (sess / "01_attack").mkdir(parents=True)
        for f in ("probe.wav", "probe.json"):
            (sess / "01_attack" / f).write_bytes((self.probe_dir / f).read_bytes())
        take = np.concatenate([np.zeros((int(3.1 * SR), 1)), rec, np.zeros((4 * SR, 1))])
        write_wav(sess / "session_take.wav", take, SR)
        self.assertEqual(run_cli("split-session", str(sess / "session_take.wav"),
                                 "--session-dir", str(sess)), 0)
        report = json.loads((sess / "split_report.json").read_text())
        self.assertEqual(report["order"], ["01_attack"])
        mp = sess / "model.json"
        save_params(params, mp)
        self.assertEqual(run_cli("analyze-attack", str(sess / "01_attack" / "probe.wav"),
                                 str(sess / "01_attack" / "recorded.wav"),
                                 "--out", str(sess / "01_attack" / "analysis"),
                                 "--model", str(mp)), 0)
        res = json.loads((sess / "01_attack" / "analysis" / "attack.json").read_text())
        self.assertTrue((sess / "01_attack" / "analysis" / "attack_report.md").exists())
        self.assertTrue(res["markers"]["found"])
        return res, report

    def check(self, attack_ms: float, name: str):
        res, report = self.render_and_analyze(attack_ms, name)
        f = report["files"][0]
        self.assertAlmostEqual(f["latency_samples"], 3.1 * SR + LAT, delta=1.0)
        self.assertAlmostEqual(res["markers"]["latency_start_samples"],
                               f["pre_samples"] + LAT - round(LAT), delta=0.5)
        meas = {r["depth_db"]: r for r in res["summary"]}
        mod = {r["depth_db"]: r for r in res["model"]["summary"]}
        self.assertEqual(sorted(meas), [6.0, 12.0])
        for d in meas:
            self.assertGreaterEqual(meas[d]["n"], 3)
            self.assertAlmostEqual(meas[d]["rise_ms"], mod[d]["rise_ms"],
                                   delta=0.15 * mod[d]["rise_ms"], msg=f"depth {d}")
            self.assertAlmostEqual(meas[d]["end_gr_db"], mod[d]["end_gr_db"], delta=0.3)
        for r in res["static"]:
            self.assertAlmostEqual(r["gr_db"], r["predicted_gr_db"], delta=0.4)
        return meas

    def test_round_trip_fast_and_slow(self):
        fast = self.check(0.3, "s_fast")
        slow = self.check(10.0, "s_slow")
        # known time constant: 10-90 % rise = tau * ln 9 = 22 ms (peak detector adds little)
        for d in slow:
            self.assertAlmostEqual(slow[d]["rise_ms"], 10.0 * np.log(9.0), delta=0.1 * 10.0 * np.log(9.0))
            self.assertGreater(slow[d]["rise_ms"], 10.0 * fast[d]["rise_ms"])

    def test_slow_attack_excludes_unsettled_bursts(self):
        # 30 ms attack: the 50 and 100 ms bursts are still rising at their end and must
        # not enter the summary median.
        res, _ = self.render_and_analyze(30.0, "s_30")
        for dep in (6.0, 12.0):
            rows = {b["duration_ms"]: b for b in res["bursts"] if b["depth_db"] == dep}
            self.assertFalse(rows[50]["plateau"])
            self.assertFalse(rows[100]["plateau"])
            self.assertTrue(rows[250]["plateau"] and rows[500]["plateau"])
            summ = {r["depth_db"]: r for r in res["summary"]}[dep]
            self.assertEqual(summ["n"], 2)
            self.assertAlmostEqual(summ["rise_ms"], rows[500]["rise_ms"], delta=0.03 * rows[500]["rise_ms"])
            ref = {r["depth_db"]: r for r in res["model"]["summary"]}[dep]
            self.assertAlmostEqual(summ["rise_ms"], ref["rise_ms"], delta=0.03 * ref["rise_ms"])
            self.assertAlmostEqual(summ["rise_ms"], 30.0 * np.log(9.0), delta=0.05 * 30.0 * np.log(9.0))

    def test_default_carrier_is_4khz(self):
        self.assertEqual(AttackConfig().carrier_hz, 4000.0)
        self.assertEqual(self.man["config"]["carrier_hz"], 4000.0)

    def test_session_discovery_keeps_other_folders(self):
        from complens.cli import _session_entries
        d = self.dir / "disc"
        for sub in ("01_main", "01_attack"):
            (d / sub).mkdir(parents=True)
            (d / sub / "probe.wav").write_bytes(b"x")
            (d / sub / "probe.json").write_text("{}")
        self.assertEqual([e[0] for e in _session_entries(d)], ["01_main", "01_attack"])


if __name__ == "__main__":
    unittest.main()
