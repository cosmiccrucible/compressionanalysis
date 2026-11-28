"""Tests for splitting one long take into per-probe recordings (unittest, numpy only)."""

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
from complens.markers import add_markers, cut_take, find_markers, split_session  # noqa: E402

SR = 48000
LAT = 211.6
PPM = 15.0


def make_files(seed: int = 3):
    rng = np.random.default_rng(seed)
    files = {}
    for name, secs in (("00_a", 1.0), ("01_b", 1.6), ("02_c", 2.3)):
        x = 0.1 * rng.standard_normal((int(secs * SR), 1))
        files[name] = add_markers(x, None, SR)
    return files


def impair(x, ppm=PPM, lat=LAT, seed=5):
    rng = np.random.default_rng(seed)
    a = ppm * 1e-6
    n = int(x.shape[0] * (1 + a)) + 400
    t = (np.arange(n) - lat) / (1 + a)
    z = np.interp(t, np.arange(x.shape[0]), x[:, 0], left=0.0, right=0.0)
    tt = np.arange(n) / SR
    z += 10 ** (-85 / 20) * rng.standard_normal(n)
    z += 10 ** (-50 / 20) * np.sqrt(2) * np.sin(2 * np.pi * 50 * tt)
    return z[:, None]


def build_take(files, order, gaps, lead=3.1, trail=4.0):
    parts = [np.zeros((int(lead * SR), 1))]
    offsets = {}
    pos = parts[0].shape[0]
    for i, name in enumerate(order):
        offsets[name] = pos
        parts.append(files[name][0])
        pos += files[name][0].shape[0]
        if i < len(order) - 1:
            g = np.zeros((int(round(gaps[i] * SR)), 1))
            parts.append(g)
            pos += g.shape[0]
    parts.append(np.zeros((int(trail * SR), 1)))
    return np.concatenate(parts), offsets


def manifests_of(files):
    return [(n, m, a.shape[0]) for n, (a, m) in files.items()]


class SplitSessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = make_files()

    def check(self, order, gaps):
        take, offsets = build_take(self.files, order, gaps)
        z = impair(take)
        rep = split_session(z, manifests_of(self.files), SR)
        self.assertEqual(rep["order"], order)
        self.assertEqual(rep["unassigned"], [])
        self.assertEqual(rep["unexplained"], [])
        for f in rep["files"]:
            truth = LAT + PPM * 1e-6 * offsets[f["name"]]
            self.assertAlmostEqual(f["latency_samples"], offsets[f["name"]] + truth, delta=1.0)
            self.assertAlmostEqual(f["drift_ppm"], PPM, delta=1.0)
            cut = cut_take(z, f)
            man = self.files[f["name"]][1]
            self.assertGreaterEqual(cut.shape[0], f["probe_len_samples"] + f["pre_samples"])
            m = find_markers(cut, man, SR)
            self.assertTrue(m["found"], f["name"])
            self.assertAlmostEqual(m["latency_start_samples"], f["pre_samples"]
                                   + (f["latency_samples"] - round(f["latency_samples"])), delta=0.2)
            self.assertAlmostEqual(m["drift_ppm"], PPM, delta=1.0)

    def test_in_order_with_gaps(self):
        self.check(["00_a", "01_b", "02_c"], [1.3, 0.0])

    def test_shuffled_order(self):
        self.check(["02_c", "00_a", "01_b"], [2.7, 0.0])

    def test_missing_end_of_last_file(self):
        take, _ = build_take(self.files, ["00_a", "01_b", "02_c"], [1.3, 0.5])
        z = impair(take)[: -int(6.0 * SR)]
        rep = split_session(z, manifests_of(self.files), SR)
        self.assertEqual(rep["unassigned"], ["02_c"])
        self.assertEqual(rep["order"], ["00_a", "01_b"])
        self.assertEqual(len(rep["unexplained"]), 1)

    def test_cut_clamped_and_zero_padded(self):
        # file starts 0.1 s into the take: the 0.25 s pre margin sticks out of the take
        x = self.files["00_a"][0]
        take = np.concatenate([np.zeros((int(0.1 * SR), 1)), x, np.zeros((int(0.05 * SR), 1))])
        rep = split_session(take, [("a", self.files["00_a"][1], x.shape[0])], SR)
        f = rep["files"][0]
        self.assertTrue(f["found"])
        self.assertLess(f["cut_start"], 0)
        cut = cut_take(take, f)
        self.assertEqual(cut.shape[0], f["cut_len"])
        self.assertGreaterEqual(cut.shape[0], x.shape[0] + f["pre_samples"] + f["post_samples"])
        self.assertTrue(find_markers(cut, self.files["00_a"][1], SR)["found"])

    def test_stereo_channel(self):
        take, _ = build_take(self.files, ["00_a", "01_b", "02_c"], [0.5, 0.5])
        z = impair(take)
        st = np.concatenate([0.3 * z, z], axis=1)  # click channel is channel 1
        rep = split_session(st, manifests_of(self.files), SR, channel=1)
        self.assertEqual(rep["unassigned"], [])
        cut = cut_take(st, rep["files"][0])
        self.assertEqual(cut.shape[1], 2)


class SplitSessionCliTests(unittest.TestCase):
    def test_cli_session_dir(self):
        files = make_files()
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            subs = {"00_calibration": ("calibration.wav", "calibration.json", "00_a"),
                    "01_main": ("probe.wav", "probe.json", "01_b"),
                    "02_dynamics": ("probe.wav", "dynamics.json", "02_c")}
            for sub, (w, j, key) in subs.items():
                (d / sub).mkdir()
                write_wav(d / sub / w, files[key][0], SR)
                (d / sub / j).write_text(json.dumps(files[key][1]))
            take, _ = build_take(files, ["02_c", "00_a", "01_b"], [1.0, 0.2])
            write_wav(d / "take.wav", impair(take), SR, 24)
            self.assertEqual(cli_main(["split-session", str(d / "take.wav"), "--session-dir", str(d)]), 0)
            for sub in subs:
                self.assertTrue((d / sub / "recorded.wav").exists())
            self.assertTrue((d / "split_report.json").exists())
            rec, _ = read_wav(d / "02_dynamics" / "recorded.wav")
            self.assertTrue(find_markers(rec, files["02_c"][1], SR)["found"])
            # existing recorded.wav is not overwritten without --force
            self.assertEqual(cli_main(["split-session", str(d / "take.wav"), "--session-dir", str(d)]), 1)
            self.assertEqual(cli_main(["split-session", str(d / "take.wav"), "--session-dir", str(d),
                                       "--force"]), 0)
            # a take without the last file: non-zero
            short = impair(take)[: int(3.1 * SR) + 1000]
            write_wav(d / "short.wav", short, SR)
            self.assertEqual(cli_main(["split-session", str(d / "short.wav"), "--session-dir", str(d),
                                       "--force"]), 1)


class SimilarLengthTests(unittest.TestCase):
    """Two files whose end-click offsets differ by less than the end search
    window must not be swapped or cross-assigned (drift gate + tie-break)."""

    def setUp(self):
        rng = np.random.default_rng(11)
        self.files = {}
        for name, secs in (("a", 2.0), ("b", 2.3)):
            x = 0.1 * rng.standard_normal((int(secs * SR), 1))
            self.files[name] = add_markers(x, None, SR)

    def test_both_played_not_swapped(self):
        take, offs = build_take(self.files, ["b", "a"], [1.0])
        res = split_session(take, manifests_of(self.files), SR)
        got = {f["name"]: f for f in res["files"] if f.get("found")}
        self.assertEqual(set(got), {"a", "b"})
        for name in ("a", "b"):
            self.assertAlmostEqual(got[name]["latency_samples"], offs[name], delta=1.0)
            self.assertLess(abs(got[name]["drift_ppm"]), 1.0)

    def test_only_one_played(self):
        take, offs = build_take(self.files, ["b"], [])
        res = split_session(take, manifests_of(self.files), SR)
        found = {f["name"]: f for f in res["files"] if f.get("found")}
        self.assertEqual(set(found), {"b"})
        self.assertIn("a", res["unassigned"])


if __name__ == "__main__":
    unittest.main()
