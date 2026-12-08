"""Tests for the wizard engine commands (unittest, numpy only).

Fast tests: plan rules, calibration verdicts, probe-library idempotence (16 kHz).
The synthetic project round trip (reference, attack, distortion in/out, finalize)
takes about a minute; the dynamics take adds a few minutes and runs only with
COMPLENS_SLOW=1.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from complens import wizard_engine as we  # noqa: E402
from complens.audio import read_wav, write_wav  # noqa: E402
from complens.cli import main as cli_main  # noqa: E402
from complens.model import CompressorParams, UniversalCompressor  # noqa: E402
from complens.signals import ProbeConfig, write_probe  # noqa: E402

SR = 48000


def run_cli(*argv: str) -> tuple[int, str, dict | None]:
    """Run complens with --json; return (exit code, stdout, parsed RESULT line)."""
    buf, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
        rc = cli_main(list(argv) + ["--json"])
    out = buf.getvalue()
    lines = [ln for ln in out.splitlines() if ln.startswith("RESULT ")]
    assert lines, f"no RESULT line in:\n{out}\n{err.getvalue()}"
    assert lines[-1] == out.rstrip("\n").splitlines()[-1], "RESULT is not the final line"
    return rc, out + err.getvalue(), json.loads(lines[-1][len("RESULT "):])


def ssl_questionnaire(**over) -> dict:
    q = {"version": 1, "unit": {"name": "SSL-like", "notes": ""}, "channels": "mono",
         "release": {"fixed_positions_s": [0.1, 0.3, 0.6, 1.2], "continuous": None,
                     "auto": True, "opto": False},
         "attack": {"positions_ms": [0.1, 0.3, 1, 3, 10, 30], "continuous": None},
         "ratio": {"positions": [], "continuous": None},
         "modes": [],
         "reference": {"attack_ms": 1, "release": 0.1, "ratio": 4},
         "optional": {"attack_sweep": True, "distortion": True, "cross_check": True,
                      "dynamics_on_fixed": False},
         "plan_size": "full"}
    q.update(over)
    return q


def la2a_questionnaire(**over) -> dict:
    q = {"version": 1, "unit": {"name": "LA-2A-like", "notes": ""}, "channels": "mono",
         "release": {"fixed_positions_s": [], "continuous": None, "auto": False, "opto": True},
         "attack": {"positions_ms": [], "continuous": None},
         "ratio": {"positions": [], "continuous": None},
         "modes": [],
         "reference": {"release": "opto"},
         "optional": {"attack_sweep": True, "distortion": True, "cross_check": True,
                      "dynamics_on_fixed": False},
         "plan_size": "full"}
    q.update(over)
    return q


def make_plan(q: dict, sr: int = SR) -> dict:
    lib = {"library_version": 1, "sample_rate": sr, "probes": {
        "main": {"duration_s": 184.0}, "main_long": {"duration_s": 609.0}}}
    return we.build_plan(we.normalize_questionnaire(q), lib, sr)


def ids(plan: dict) -> list[str]:
    return [t["id"] for t in plan["takes"]]


class PlanTests(unittest.TestCase):
    def check_schema(self, plan: dict) -> None:
        self.assertEqual(plan["version"], 1)
        self.assertEqual([t["index"] for t in plan["takes"]], list(range(1, len(plan["takes"]) + 1)))
        self.assertEqual(len(set(ids(plan))), len(plan["takes"]))
        phases = [t["phase"] for t in plan["takes"]]
        self.assertEqual(phases, sorted(phases))
        # the memory screen is always the first take and the only one that sets the threshold
        self.assertEqual((plan["takes"][0]["id"], plan["takes"][0]["probe"]), ("screen", "screen"))
        self.assertEqual([t["id"] for t in plan["takes"] if t["sets_threshold"]], ["screen"])
        self.assertEqual(plan["replan_after"], [t["id"] for t in plan["takes"] if t["probe"] == "screen"])
        self.assertIn("screen_verdicts", plan)
        self.assertEqual(sum(1 for t in plan["takes"] if t["reference"]), 1)
        self.assertTrue(next(t for t in plan["takes"] if t["id"] == "ref")["reference"])
        for t in plan["takes"]:
            for k in ("index", "id", "phase", "probe", "mode", "reference", "optional",
                      "sets_threshold", "default_selected", "settings", "purpose", "instructions",
                      "est_duration_s"):
                self.assertIs(t["default_selected"], True)      # before any verdict
                self.assertIn(k, t)
            self.assertIn(t["settings"]["compressor"], ("in", "out"))
            self.assertIn(t["settings"]["release_behaviour"], ("fixed", "auto", "opto"))
            self.assertIn("Leave THRESHOLD / PEAK REDUCTION / INPUT as calibrated.", t["instructions"])
            self.assertEqual(t["phase"], 1 if t["probe"] in ("screen", "main", "main_long") else 2)
        self.assertAlmostEqual(plan["est_total_s"],
                               sum(t["est_duration_s"] for t in plan["takes"]), delta=0.2)

    def test_ssl_like(self):
        plan = make_plan(ssl_questionnaire())
        self.check_schema(plan)
        t = {x["id"]: x for x in plan["takes"]}
        self.assertEqual(set(t), {"screen", "screen_auto", "ref", "rel_0.3", "rel_0.6", "rel_1.2",
                                  "auto", "xcheck",
                                  "dyn_auto", "dist_in", "dist_out", "hyst", "det",
                                  "atk_0.1", "atk_0.3", "atk_1", "atk_3", "atk_10", "atk_30"})
        self.assertEqual([x["id"] for x in plan["takes"][:3]], ["screen", "screen_auto", "ref"])
        self.assertEqual(t["ref"]["probe"], "main")
        self.assertEqual(t["ref"]["settings"], {"release_behaviour": "fixed", "release_s": 0.1,
                                                "attack_ms": 1, "ratio": 4, "compressor": "in"})
        self.assertEqual(t["ref"]["instructions"],
                         "Set RELEASE to 0.1 s, ATTACK to 1 ms, RATIO 4:1. "
                         "Leave THRESHOLD / PEAK REDUCTION / INPUT as calibrated.")
        self.assertEqual(t["auto"]["settings"]["release_behaviour"], "auto")
        self.assertNotIn("release_s", t["auto"]["settings"])
        self.assertEqual((t["xcheck"]["settings"]["attack_ms"], t["xcheck"]["settings"]["release_s"]),
                         (3, 0.6))
        for k in ("dyn_auto", "dist_in", "dist_out", "hyst", "det"):
            self.assertEqual(t[k]["phase"], 2)
        self.assertEqual(t["dyn_auto"]["probe"], "dynamics")
        for k in ("atk_0.1", "atk_30"):
            self.assertEqual((t[k]["probe"], t[k]["phase"]), ("attack", 2))
            self.assertEqual(t[k]["settings"]["release_s"], 0.1)  # fastest fixed release
        self.assertEqual(t["dist_in"]["settings"]["compressor"], "in")
        self.assertEqual(t["dist_out"]["settings"]["compressor"], "out")
        self.assertIn("COMPRESSOR OUT", t["dist_out"]["instructions"])
        order = ids(plan)
        self.assertEqual(order.index("dist_out"), order.index("dist_in") + 1)
        atk = [x for x in order if x.startswith("atk_")]
        vals = [float(x[4:]) for x in atk]
        self.assertIn(vals, (sorted(vals), sorted(vals, reverse=True)))   # one sweep
        self.assertEqual(atk, [order[i] for i in range(order.index(atk[0]), order.index(atk[0]) + 6)])
        rel = [float(x[4:]) for x in order if x.startswith("rel_")]
        self.assertEqual(rel, sorted(rel))
        self.assertEqual(t["ref"]["est_duration_s"], 184.0)
        self.assertTrue(t["ref"]["reference"] and not t["atk_1"]["reference"])
        self.assertTrue(t["atk_1"]["optional"] and not t["rel_0.3"]["optional"])

    def test_optional_flags_off(self):
        q = ssl_questionnaire(optional={"attack_sweep": False, "distortion": False,
                                        "cross_check": False, "dynamics_on_fixed": False})
        plan = make_plan(q)
        self.assertEqual(set(ids(plan)), {"screen", "screen_auto", "ref", "rel_0.3", "rel_0.6",
                                          "rel_1.2", "auto", "dyn_auto", "hyst", "det"})
        q = ssl_questionnaire(optional={"dynamics_on_fixed": True})
        t = {x["id"]: x for x in make_plan(q)["takes"]}
        self.assertEqual(t["dyn_r1.2"]["settings"]["release_s"], 1.2)
        self.assertEqual(t["dyn_r1.2"]["probe"], "dynamics")

    def test_la2a_like(self):
        plan = make_plan(la2a_questionnaire())
        self.check_schema(plan)
        self.assertEqual(ids(plan), ["screen", "ref", "dyn_opto", "dist_in", "dist_out", "hyst", "det"])
        ref = plan["takes"][1]
        self.assertEqual(ref["probe"], "main_long")
        self.assertEqual(ref["settings"]["release_behaviour"], "opto")
        self.assertEqual(ref["est_duration_s"], 609.0)
        self.assertNotIn("attack_ms", ref["settings"])
        self.assertIn("optical", ref["instructions"])
        self.assertNotIn("RELEASE to", ref["instructions"])
        # an opto unit with no controls may leave the reference empty
        self.assertEqual(ids(make_plan(la2a_questionnaire(reference={}))), ids(plan))

    def test_opto_with_fixed_positions_uses_main(self):
        q = ssl_questionnaire()
        q["release"]["opto"] = True
        plan = make_plan(q)
        self.assertEqual(next(t for t in plan["takes"] if t["id"] == "ref")["probe"], "main")
        self.assertIn("dyn_opto", ids(plan))

    def test_auto_reference(self):
        q = ssl_questionnaire(reference={"attack_ms": 1, "release": "auto", "ratio": 4})
        plan = make_plan(q)
        self.assertEqual(plan["takes"][1]["settings"]["release_behaviour"], "auto")
        self.assertEqual(ids(plan)[:2], ["screen", "ref"])
        self.assertNotIn("screen_auto", ids(plan))        # the reference screen is already auto
        self.assertNotIn("auto", ids(plan))               # the reference is the auto take
        self.assertIn("rel_0.1", ids(plan))               # no fixed position equals the reference

    def test_modes(self):
        q = ssl_questionnaire(modes=["Normal", "Fast Mode"])
        plan = make_plan(q)
        one = make_plan(ssl_questionnaire())
        self.assertEqual(len(plan["takes"]), 2 * len(one["takes"]))
        self.assertEqual(len(set(ids(plan))), len(plan["takes"]))
        t = plan["takes"]
        n1 = len(one["takes"])
        phase1 = [x for x in t if x["phase"] == 1]
        # all screens first, then the refs (modes grouped); each mode's screen sets its threshold
        self.assertEqual([x["id"] for x in phase1[:4]], ["screen_normal", "screen_auto_normal",
                                                          "screen_fast_mode", "screen_auto_fast_mode"])
        self.assertEqual([x["id"] for x in phase1[4:6]], ["ref_normal"] + [phase1[5]["id"]])
        ref2 = next(x for x in phase1 if x["id"] == "ref_fast_mode")
        self.assertTrue(ref2["reference"] and phase1[4]["reference"])
        self.assertEqual([x["id"] for x in t if x["sets_threshold"]],
                         ["screen_normal", "screen_fast_mode"])
        self.assertEqual(plan["replan_after"], ["screen_normal", "screen_auto_normal",
                                                "screen_fast_mode", "screen_auto_fast_mode"])
        rest = [x["mode"] for x in phase1[4:]]
        self.assertEqual(rest, ["Normal"] * (len(rest) // 2) + ["Fast Mode"] * (len(rest) // 2))
        self.assertTrue(all(x["settings"]["mode"] == x["mode"] for x in t))
        self.assertIn("Select MODE Fast Mode.", ref2["instructions"])
        self.assertEqual([x["phase"] for x in t], sorted(x["phase"] for x in t))
        self.assertEqual(len([x for x in t if x["reference"]]), 2)
        self.assertEqual(n1 * 2, len(t))

    def test_quick_vs_full(self):
        base = ssl_questionnaire(
            release={"fixed_positions_s": [], "continuous": {"min": 0.05, "max": 1.0},
                     "auto": False, "opto": False},
            attack={"positions_ms": [], "continuous": {"min": 0.1, "max": 30}},
            reference={"attack_ms": 1, "release": 0.3, "ratio": 4})
        full = make_plan(dict(base, plan_size="full"))
        quick = make_plan(dict(base, plan_size="quick"))
        for plan, n_rel, n_atk in ((full, 5, 6), (quick, 3, 3)):
            self.check_schema(plan)
            self.assertEqual(len([i for i in ids(plan) if i.startswith("rel_")]), n_rel, ids(plan))
            self.assertEqual(len([i for i in ids(plan) if i.startswith("atk_")]), n_atk, ids(plan))
        self.assertLess(quick["est_total_s"], full["est_total_s"])
        # log spacing: end points are the range limits
        rel = [float(i[4:]) for i in ids(full) if i.startswith("rel_")]
        self.assertEqual((min(rel), max(rel)), (0.05, 1.0))
        # fixed attack positions: quick keeps first / middle / last
        q = make_plan(ssl_questionnaire(plan_size="quick"))
        self.assertEqual(sorted(float(i[4:]) for i in ids(q) if i.startswith("atk_")), [0.1, 3.0, 30.0])
        f = make_plan(ssl_questionnaire(plan_size="full"))
        self.assertEqual(len([i for i in ids(f) if i.startswith("atk_")]), 6)

    def test_xcheck_skipped_when_it_repeats_a_take(self):
        # reference attack 3 ms; the middle attack (3) and middle release (0.6) are the
        # settings of the rel_0.6 take, so the cross-check would duplicate it
        q = ssl_questionnaire(attack={"positions_ms": [1, 3, 10], "continuous": None},
                              reference={"attack_ms": 3, "release": 0.1, "ratio": 4})
        plan = make_plan(q)
        self.assertIn("rel_0.6", ids(plan))
        self.assertNotIn("xcheck", ids(plan))
        self.assertIn("xcheck", ids(make_plan(ssl_questionnaire())))
        # the screen takes deliberately repeat the reference / auto settings: left out here
        settings = [json.dumps(t["settings"], sort_keys=True) for t in plan["takes"]
                    if t["phase"] == 1 and t["probe"] != "screen"]
        self.assertEqual(len(settings), len(set(settings)))

    def test_continuous_snaps_to_reference(self):
        base = ssl_questionnaire(
            release={"fixed_positions_s": [], "continuous": {"min": 0.05, "max": 1.0},
                     "auto": False, "opto": False},
            attack={"positions_ms": [], "continuous": {"min": 0.1, "max": 30}},
            reference={"attack_ms": 1, "release": 0.24, "ratio": 4})
        plan = make_plan(base)
        rel = [i for i in ids(plan) if i.startswith("rel_")]
        self.assertNotIn("rel_0.224", rel)         # within 10 % of the 0.24 s reference
        self.assertEqual(len(rel), 4)
        # attack positions near the reference attack snap to it exactly
        q = dict(base, reference={"attack_ms": 0.95, "release": 0.24, "ratio": 4})
        atk = [t["settings"]["attack_ms"] for t in make_plan(q)["takes"] if t["probe"] == "attack"]
        self.assertEqual(len(atk), len(set(atk)))
        self.assertIn(0.95, atk)

    def test_attack_control_needs_reference_attack(self):
        q = ssl_questionnaire(reference={"release": 0.1, "ratio": 4})
        with self.assertRaises(we.WizardError) as cm:
            we.normalize_questionnaire(q)
        self.assertIn("attack_ms", str(cm.exception))

    def test_ratio_positions(self):
        plan = make_plan(ssl_questionnaire(ratio={"positions": [2, 4, 8, 20], "continuous": None}))
        r = [i for i in ids(plan) if i.startswith("ratio_")]
        self.assertEqual(sorted(r), ["ratio_2", "ratio_20", "ratio_8"])   # 4 is the reference
        t = {x["id"]: x for x in plan["takes"]}
        self.assertEqual(t["ratio_8"]["settings"]["ratio"], 8)
        self.assertEqual(t["ratio_8"]["settings"]["release_s"], 0.1)
        self.assertIn("RATIO 8:1", t["ratio_8"]["instructions"])

    def test_blank_release_means_no_control(self):
        # LA-2A style: no release control at all is measured as an opto / program-dependent release
        q = la2a_questionnaire(release={"fixed_positions_s": [], "continuous": None,
                                        "auto": False, "opto": False}, reference={})
        n = we.normalize_questionnaire(q)
        self.assertTrue(n["release"]["opto"] and n["release"]["no_control"])
        plan = make_plan(q)
        self.assertEqual(ids(plan), ["screen", "ref", "dyn_opto", "dist_in", "dist_out", "hyst", "det"])
        self.assertIn("no release control", plan["takes"][1]["instructions"])

    def test_zero_or_none_reference_means_absent(self):
        # the GUI used to write "none" / blank as 0.0
        for blank in (0.0, 0, "", "none", None):
            q = la2a_questionnaire(release={"fixed_positions_s": [], "continuous": None,
                                            "auto": False, "opto": False},
                                   reference={"release": blank, "attack_ms": blank, "ratio": blank})
            self.assertEqual(ids(make_plan(q)), ["screen", "ref", "dyn_opto", "dist_in", "dist_out", "hyst", "det"],
                             blank)

    def test_invalid(self):
        bad = {
            "no release section": {k: v for k, v in ssl_questionnaire().items() if k != "release"},
            "empty reference": ssl_questionnaire(reference={}),
            "missing reference": {k: v for k, v in ssl_questionnaire().items() if k != "reference"},
            "reference without release": ssl_questionnaire(reference={"attack_ms": 1, "ratio": 4}),
            "auto reference but no auto": ssl_questionnaire(
                release={"fixed_positions_s": [0.1], "continuous": None, "auto": False, "opto": False},
                reference={"release": "auto"}),
            "bad release value": ssl_questionnaire(reference={"release": "slow"}),
            "bad plan size": ssl_questionnaire(plan_size="huge"),
            "bad continuous": ssl_questionnaire(
                release={"fixed_positions_s": [], "continuous": {"min": 2, "max": 1},
                         "auto": False, "opto": False}),
            "not an object": [1, 2],
            "duplicate modes": ssl_questionnaire(modes=["A", "A"]),
        }
        for name, q in bad.items():
            with self.assertRaises(we.WizardError, msg=name):
                we.normalize_questionnaire(q)

    def test_cli_plan_and_invalid(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            qp, pp = td / "q.json", td / "plan.json"
            lib = td / "lib"
            lib.mkdir()
            (lib / "library.json").write_text(json.dumps(
                {"library_version": 1, "sample_rate": 44100, "probes": {
                    "main": {"duration_s": 100.0}, "main_long": {"duration_s": 300.0}}}))
            # a project.json containing the questionnaire
            qp.write_text(json.dumps({"questionnaire": ssl_questionnaire(), "source": "hardware"}))
            rc, out, res = run_cli("plan", "--questionnaire", str(qp), "--library", str(lib),
                                   "--out", str(pp))
            self.assertEqual(rc, 0, out)
            self.assertTrue(res["ok"])
            plan = json.loads(pp.read_text())
            self.assertEqual(plan["sample_rate"], 44100)
            self.assertEqual(plan["takes"][0]["probe"], "screen")
            self.assertEqual(next(t for t in plan["takes"] if t["id"] == "ref")["est_duration_s"], 100.0)
            self.assertEqual(res["n_takes"], len(plan["takes"]))
            # a bare questionnaire
            qp.write_text(json.dumps(la2a_questionnaire()))
            rc, out, res = run_cli("plan", "--questionnaire", str(qp), "--out", str(pp))
            self.assertEqual(rc, 0, out)
            self.assertEqual(res["take_ids"][:3], ["screen", "ref", "dyn_opto"])
            # invalid
            qp.write_text(json.dumps(ssl_questionnaire(reference={})))
            rc, out, res = run_cli("plan", "--questionnaire", str(qp), "--out", str(pp))
            self.assertEqual(rc, 1)
            self.assertFalse(res["ok"])
            self.assertIn("reference is empty", res["error"])
            qp.write_text(json.dumps({"unrelated": 1}))
            rc, out, res = run_cli("plan", "--questionnaire", str(qp), "--out", str(pp))
            self.assertEqual(rc, 1)
            rc, out, res = run_cli("plan", "--questionnaire", str(td / "missing.json"), "--out", str(pp))
            self.assertEqual(rc, 1)


class LibraryTests(unittest.TestCase):
    def test_probe_library_idempotent(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "lib"
            t0 = time.time()
            rc, text, res = run_cli("probe-library", "--out", str(out), "--sr", "16000")
            first_s = time.time() - t0
            self.assertEqual(rc, 0, text)
            self.assertFalse(res["skipped"])
            lib = json.loads((out / "library.json").read_text())
            self.assertEqual(lib["library_version"], we.LIBRARY_VERSION)
            self.assertEqual(we.LIBRARY_VERSION, 5)
            self.assertEqual(lib["sample_rate"], 16000)
            self.assertEqual(set(lib["probes"]),
                             {"calibration", "loop", "screen", "main", "main_long",
                              "dynamics_generic"})
            for pid, v in lib["probes"].items():
                self.assertTrue((out / v["wav"]).exists(), pid)
                self.assertTrue((out / v["manifest"]).exists(), pid)
                self.assertEqual(set(v), {"wav", "manifest", "duration_s", "kind", "purpose"})
                man = json.loads((out / v["manifest"]).read_text())
                self.assertIn("markers", man, pid)
                x, sr = read_wav(out / v["wav"])
                self.assertEqual((sr, x.shape[1]), (16000, 1), pid)
                self.assertAlmostEqual(x.shape[0] / sr, v["duration_s"], delta=0.01)
            self.assertEqual(lib["probes"]["calibration"]["manifest"], "calibration/calibration.json")
            self.assertEqual(lib["probes"]["loop"]["manifest"], "loop/loop.json")
            self.assertEqual(lib["probes"]["dynamics_generic"]["manifest"], "dynamics_generic_v5/dynamics.json")
            self.assertEqual(lib["probes"]["main"]["manifest"], "main_v4/probe.json")
            self.assertEqual(lib["probes"]["screen"]["manifest"], "screen/screen.json")
            self.assertEqual(lib["probes"]["screen"]["kind"], "screen")
            self.assertLessEqual(lib["probes"]["screen"]["duration_s"], 75.0)
            self.assertGreater(lib["probes"]["main_long"]["duration_s"],
                               2 * lib["probes"]["main"]["duration_s"])
            self.assertGreater(res["size_bytes"], 1_000_000)
            # calibration content: 1 kHz, -18 dBFS RMS, 3 s then 2 s silence
            cal = json.loads((out / "calibration/calibration.json").read_text())["calibration"]
            self.assertEqual((cal["tone_duration"], cal["silence_duration"]), (3.0, 2.0))
            x, sr = read_wav(out / "calibration/calibration.wav")
            a = int(round((cal["tone_start"] + 1.0) * sr))
            seg = x[a:a + sr, 0].astype(np.float64)
            self.assertAlmostEqual(20 * np.log10(np.sqrt(np.mean(seg ** 2))), -18.0, delta=0.05)

            stamp = (out / "library.json").stat().st_mtime_ns
            wav_stamp = (out / "main_v4/probe.wav").stat().st_mtime_ns
            t0 = time.time()
            rc, text, res2 = run_cli("probe-library", "--out", str(out), "--sr", "16000")
            self.assertEqual(rc, 0)
            self.assertTrue(res2["skipped"])
            self.assertEqual((out / "library.json").stat().st_mtime_ns, stamp)
            self.assertEqual((out / "main_v4/probe.wav").stat().st_mtime_ns, wav_stamp)
            self.assertLess(time.time() - t0, first_s)
            # a missing file triggers regeneration
            (out / "loop" / "loop.wav").unlink()
            rc, text, res3 = run_cli("probe-library", "--out", str(out), "--sr", "16000")
            self.assertFalse(res3["skipped"])
            self.assertTrue((out / "loop" / "loop.wav").exists())
            # --force regenerates
            rc, text, res4 = run_cli("probe-library", "--out", str(out), "--sr", "16000", "--force")
            self.assertFalse(res4["skipped"])
            self.assertGreater((out / "library.json").stat().st_mtime_ns, stamp)
            # another rate is not up to date
            rc, text, res5 = run_cli("probe-library", "--out", str(out), "--sr", "8000")
            self.assertFalse(res5["skipped"])
            self.assertEqual(json.loads((out / "library.json").read_text())["sample_rate"], 8000)


def simulate_recording(played: np.ndarray, gain_db: float, delay: int = 1234,
                       noise_db: float = -90.0, seed: int = 3) -> np.ndarray:
    x = played[:, 0].astype(np.float64) * 10.0 ** (gain_db / 20.0)
    out = np.zeros(delay + x.size + SR)
    out[delay:delay + x.size] = x
    out += np.random.default_rng(seed).standard_normal(out.size) * 10.0 ** (noise_db / 20.0)
    return out[:, None]


class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.td.name)
        audio, man = we.build_calibration(SR)
        write_wav(cls.dir / "calibration.wav", audio, SR, bit_depth=32)
        (cls.dir / "calibration.json").write_text(json.dumps(man))
        cls.audio = audio
        (cls.dir / "loop.json").write_text(json.dumps({"loop_gain_db": -2.0}))

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def run_cal(self, gain_db: float, loop: bool = False, **kw):
        rec = simulate_recording(self.audio, gain_db, **kw)
        write_wav(self.dir / "rec.wav", rec, SR, bit_depth=32)
        argv = ["analyze-calibration", str(self.dir / "calibration.wav"), str(self.dir / "rec.wav"),
                "--out", str(self.dir / "cal_out.json")]
        if loop:
            argv += ["--loop", str(self.dir / "loop.json")]
        rc, text, res = run_cli(*argv)
        out = json.loads((self.dir / "cal_out.json").read_text())
        return rc, res, out

    def test_ok_10_db(self):
        rc, res, out = self.run_cal(-10.0)
        self.assertEqual(rc, 0)
        self.assertEqual(out["verdict"], "ok")
        self.assertAlmostEqual(out["gr_db"], 10.0, delta=0.05)
        self.assertAlmostEqual(out["played_rms_db"], -18.0, delta=0.05)
        self.assertAlmostEqual(out["recorded_rms_db"], -28.0, delta=0.05)
        self.assertEqual(out["loop_gain_db"], 0.0)
        self.assertEqual(out["latency_samples"], 1234)
        self.assertEqual(out["suggest_threshold_change_db"], 0.0)
        self.assertEqual(out["reasons"], [])
        self.assertEqual(set(out), {"version", "gr_db", "recorded_rms_db", "played_rms_db",
                                    "loop_gain_db", "latency_samples", "verdict", "reasons",
                                    "suggest_threshold_change_db", "suggestion"})
        self.assertTrue(res["ok"])

    def test_fail_low_gr(self):
        rc, res, out = self.run_cal(-0.2)
        self.assertEqual(rc, 2)
        self.assertEqual(out["verdict"], "fail")
        self.assertAlmostEqual(out["gr_db"], 0.2, delta=0.05)
        self.assertEqual(out["suggest_threshold_change_db"], -13.0)   # -(10 - 0.2) / 0.75 = -13.07
        self.assertIn("lower the threshold", out["suggestion"])
        self.assertIn("pproximate", out["suggestion"])
        self.assertTrue(out["reasons"])
        self.assertFalse(res["ok"])
        self.assertEqual(res["exit_code"], 2)

    def test_loop_gain_removed(self):
        # the loop itself is -2 dB; total recorded gain -12 dB means 10 dB of GR
        rc, res, out = self.run_cal(-12.0, loop=True)
        self.assertEqual(rc, 0)
        self.assertEqual(out["loop_gain_db"], -2.0)
        self.assertAlmostEqual(out["gr_db"], 10.0, delta=0.05)
        self.assertEqual(out["verdict"], "ok")
        # a loop of -2 dB and a take at only -2.2 dB total: 0.2 dB GR, a fail
        rc, res, out = self.run_cal(-2.2, loop=True)
        self.assertEqual((rc, out["verdict"]), (2, "fail"))
        self.assertAlmostEqual(out["gr_db"], 0.2, delta=0.05)
        # without the loop json the same take reads as 2.2 dB GR: a warning
        rc, res, out = self.run_cal(-2.2, loop=False)
        self.assertEqual((rc, out["verdict"]), (0, "warn"))

    def test_bands(self):
        cases = [(3.0, "warn"), (4.5, "ok"), (17.5, "ok"), (20.0, "warn"), (24.0, "warn"),
                 (27.0, "fail"), (0.5, "fail"), (-1.0, "fail")]
        for gr, verdict in cases:
            rc, res, out = self.run_cal(-gr)
            self.assertEqual(out["verdict"], verdict, f"GR {gr}")
            self.assertEqual(rc, 2 if verdict == "fail" else 0)
        self.assertEqual(we.calibration_verdict(4.0)[0], "ok")
        self.assertEqual(we.calibration_verdict(18.0)[0], "ok")
        self.assertEqual(we.calibration_verdict(1.0)[0], "warn")
        self.assertEqual(we.calibration_verdict(25.0)[0], "warn")
        self.assertEqual(we.calibration_verdict(25.1)[0], "fail")
        self.assertEqual(we.calibration_verdict(0.99)[0], "fail")

    def test_suggestion_numbers(self):
        self.assertEqual(we.suggest_threshold_change(10.0), 0.0)
        self.assertEqual(we.suggest_threshold_change(20.0), 13.5)    # 13.33 -> 13.5
        self.assertEqual(we.suggest_threshold_change(0.2), -13.0)
        self.assertEqual(we.suggest_threshold_change(5.0), -6.5)     # -6.67 -> -6.5
        rc, res, out = self.run_cal(-20.0)
        self.assertEqual(out["suggest_threshold_change_db"], 13.5)
        self.assertIn("raise the threshold", out["suggestion"])

    def test_no_signal_and_clipped_give_no_threshold_suggestion(self):
        # tone present at the markers but the tone window is silent
        rec = simulate_recording(self.audio, -10.0)
        man = json.loads((self.dir / "calibration.json").read_text())["calibration"]
        a, b = int(man["tone_start"] * SR) + 1234, int((man["tone_start"] + man["tone_duration"]) * SR) + 1234
        rec[a:b] = 0.0
        write_wav(self.dir / "rec_nosig.wav", rec, SR, bit_depth=32)
        rc, text, res = run_cli("analyze-calibration", str(self.dir / "calibration.wav"),
                                str(self.dir / "rec_nosig.wav"), "--out", str(self.dir / "o2.json"))
        out = json.loads((self.dir / "o2.json").read_text())
        self.assertEqual((rc, out["verdict"]), (2, "fail"))
        self.assertIsNone(out["suggest_threshold_change_db"])
        self.assertIn("routing", out["suggestion"])
        rc, res, out = self.run_cal(+20.0)            # clips
        self.assertEqual((rc, out["verdict"]), (2, "fail"))
        self.assertIsNone(out["suggest_threshold_change_db"])
        self.assertIn("Reduce the level", out["suggestion"])
        self.assertNotIn("threshold", out["suggestion"])

    def test_no_markers_and_silence(self):
        rec = np.zeros((self.audio.shape[0], 1))
        write_wav(self.dir / "rec_silent.wav", rec, SR, bit_depth=32)
        rc, text, res = run_cli("analyze-calibration", str(self.dir / "calibration.wav"),
                                str(self.dir / "rec_silent.wav"), "--out", str(self.dir / "o.json"))
        self.assertEqual(rc, 2)
        o = json.loads((self.dir / "o.json").read_text())
        self.assertEqual(o["verdict"], "fail")
        self.assertIsNone(o["suggest_threshold_change_db"])
        rc, text, res = run_cli("analyze-calibration", str(self.dir / "nope.wav"),
                                str(self.dir / "rec_silent.wav"), "--out", str(self.dir / "o.json"))
        self.assertEqual(rc, 1)


# ---------------------------------------------------------------------------
# synthetic project round trip
# ---------------------------------------------------------------------------

UNIT = dict(threshold_db=-30.0, ratio=4.0, attack_ms=1.0, release_ms=100.0)
LATENCY = 150


def render_take(probe_wav: Path, dst: Path, bypass: bool = False) -> None:
    """The recorded take: the probe through a small synthetic compressor (or bypassed),
    with a latency and some trailing silence."""
    x, sr = read_wav(probe_wav)
    y = x if bypass else UniversalCompressor(CompressorParams(**UNIT), sr, 1).process(x)[0]
    y = np.concatenate([np.zeros((LATENCY, 1)), y, np.zeros((500, 1))])
    write_wav(dst, y, sr, bit_depth=32)


def add_take(project: Path, n: int, tid: str, probe: str, wav: Path, manifest: Path,
             settings: dict, reference: bool = False, bypass: bool = False) -> Path:
    d = project / "takes" / f"{n:02d}_{tid}"
    d.mkdir(parents=True, exist_ok=True)
    render_take(wav, d / "recorded.wav", bypass=bypass)
    (d / "take.json").write_text(json.dumps({
        "id": tid, "probe": probe, "probe_wav": str(wav), "probe_manifest": str(manifest),
        "library_version": 1, "settings": settings, "reference": reference}))
    return d


def quick_main_probe(out: Path) -> tuple[Path, Path]:
    cfg = ProbeConfig(sample_rate=SR, channels=1)       # the "quick" recipe of `complens probe --quick`
    cfg.static_step_s, cfg.static_gap_s = 0.55, 0.12
    cfg.knee_step_s, cfg.knee_gap_s = 0.28, 0.08
    cfg.release_tail_s, cfg.burst_gap_s = 1.2, 0.5
    cfg.include_hysteresis_sweep = cfg.include_program_noise = False
    return write_probe(out, cfg, markers=True)


class RoundTripTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        cls.proj = Path(cls.td.name) / "project"
        cls.proj.mkdir()
        cls.t0 = time.time()
        main_wav, main_json = quick_main_probe(Path(cls.td.name) / "lib" / "main")
        base = {"release_behaviour": "fixed", "release_s": 0.1, "attack_ms": 1, "ratio": 4,
                "compressor": "in"}
        cls.ref_dir = add_take(cls.proj, 1, "ref", "main", main_wav, main_json, base, reference=True)
        cls.base = base
        from complens.memory_screen import write_screen_probe
        scr_wav, scr_json, _ = write_screen_probe(Path(cls.td.name) / "lib" / "screen", SR,
                                                  we.CAL_LEVEL_DB)
        cls.screen_dir = add_take(cls.proj, 6, "screen", "screen", scr_wav, scr_json, base)

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def test_1_reference_take(self):
        rc, text, res = run_cli("analyze-take", "--project", str(self.proj), "--take",
                                str(self.ref_dir), "--no-validate")
        self.assertEqual(rc, 0, text)
        s = json.loads((self.ref_dir / "analysis" / "take_summary.json").read_text())
        self.assertTrue(s["ok"])
        self.assertEqual(s["probe"], "main")
        self.assertTrue(4 <= len(s["fields"]) <= 8)
        self.assertAlmostEqual(s["fields"]["threshold_db"], UNIT["threshold_db"], delta=1.5)
        self.assertAlmostEqual(s["fields"]["ratio"], UNIT["ratio"], delta=0.5)
        self.assertTrue(s["markers"]["found"])
        self.assertAlmostEqual(s["markers"]["latency_samples"], LATENCY, delta=1)
        for f in ("analysis.json", "model.json", "report.html", "take_summary.json"):
            self.assertTrue((self.ref_dir / "analysis" / f).exists(), f)
        self.assertTrue((self.proj / "reference_model.json").exists())
        self.assertEqual(res["take"], "ref")

    def test_2_session_probes_and_takes(self):
        self.assertTrue((self.proj / "reference_model.json").exists(), "run after test_1")
        sp = self.proj / "session_probes"
        rc, text, res = run_cli("make-session-probes", "--model", str(self.proj / "reference_model.json"),
                                "--out", str(sp), "--kinds", "attack,distortion")
        self.assertEqual(rc, 0, text)
        lib = json.loads((sp / "library.json").read_text())
        self.assertEqual(lib["library_version"], we.LIBRARY_VERSION)
        self.assertEqual(set(lib["probes"]), {"attack", "distortion"})
        for pid, v in lib["probes"].items():
            self.assertEqual(v["kind"], pid)
            self.assertTrue((sp / v["wav"]).exists() and (sp / v["manifest"]).exists())
            self.assertIn("markers", json.loads((sp / v["manifest"]).read_text()))
        # the analysis json works as the model argument too
        rc, text, res = run_cli("make-session-probes", "--model",
                                str(self.ref_dir / "analysis" / "analysis.json"),
                                "--out", str(self.proj / "sp2"), "--kinds", "attack")
        self.assertEqual(rc, 0, text)
        rc, text, res = run_cli("make-session-probes", "--model", str(self.proj / "reference_model.json"),
                                "--out", str(self.proj / "sp3"), "--kinds", "bogus")
        self.assertEqual(rc, 1)

        atk = dict(self.base, attack_ms=3)
        add_take(self.proj, 2, "atk_3", "attack", sp / "attack/probe.wav", sp / "attack/probe.json", atk)
        add_take(self.proj, 3, "dist_in", "distortion", sp / "distortion/probe.wav",
                 sp / "distortion/probe.json", self.base)
        add_take(self.proj, 4, "dist_out", "distortion", sp / "distortion/probe.wav",
                 sp / "distortion/probe.json", dict(self.base, compressor="out"), bypass=True)
        if os.environ.get("COMPLENS_SLOW"):
            rc, text, res = run_cli("make-session-probes", "--model",
                                    str(self.proj / "reference_model.json"), "--out", str(sp),
                                    "--kinds", "dynamics")
            self.assertEqual(rc, 0, text)
            add_take(self.proj, 5, "dyn_auto", "dynamics", sp / "dynamics/probe.wav",
                     sp / "dynamics/dynamics.json",
                     {"release_behaviour": "auto", "attack_ms": 1, "ratio": 4, "compressor": "in"})

    def test_2b_screen_take(self):
        rc, text, res = run_cli("analyze-take", "--project", str(self.proj), "--take",
                                str(self.screen_dir), "--no-validate")
        self.assertEqual(rc, 0, text)
        self.assertEqual(res["probe"], "screen")
        f = res["fields"]
        self.assertEqual(set(f), {"verdict", "duration_ratio", "history_ratio", "residual_diff_db"})
        self.assertEqual(f["verdict"], "none")      # a single-release synthetic unit
        ms = json.loads((self.screen_dir / "analysis" / "memory_screen.json").read_text())
        self.assertEqual(ms["verdict"], "none")
        self.assertEqual(set(ms["curves"]), {"short", "long", "rested", "hit"})
        s = json.loads((self.screen_dir / "analysis" / "take_summary.json").read_text())
        self.assertTrue(s["ok"], s)
        self.assertEqual(s["fields"], f)

    def test_3_bad_take_is_reported(self):
        # an attack take recorded as silence: the markers cannot be found
        sp = self.proj / "session_probes"
        d = add_take(self.proj, 9, "atk_bad", "attack", sp / "attack/probe.wav",
                     sp / "attack/probe.json", dict(self.base, attack_ms=10))
        x, sr = read_wav(d / "recorded.wav")
        write_wav(d / "recorded.wav", np.zeros_like(x), sr, bit_depth=32)
        rc, text, res = run_cli("analyze-take", "--project", str(self.proj), "--take", str(d))
        self.assertIn(rc, (1, 2), text)
        self.assertFalse(res["ok"])
        s = json.loads((d / "analysis" / "take_summary.json").read_text())
        self.assertFalse(s["ok"])
        self.assertTrue(s["reasons"])

    def test_3b_failed_screen_leaves_no_valid_verdict(self):
        from complens.memory_screen import load_screen_summary
        base_dir = self.screen_dir
        tj = json.loads((base_dir / "take.json").read_text())
        d = self.proj / "takes" / "10_screen_bad"
        d.mkdir()
        x, sr = read_wav(base_dir / "recorded.wav")
        write_wav(d / "recorded.wav", np.zeros_like(x), sr, bit_depth=32)
        (d / "take.json").write_text(json.dumps(dict(tj, id="screen_bad")))
        rc, text, res = run_cli("analyze-take", "--project", str(self.proj), "--take", str(d))
        self.assertIn(rc, (1, 2), text)
        mp = d / "analysis" / "memory_screen.json"
        if mp.exists():     # written for inspection, but marked not ok
            self.assertFalse(json.loads(mp.read_text())["ok"])
        self.assertIsNone(load_screen_summary(self.proj, "screen_bad"))

    def test_4_finalize(self):
        rc, text, res = run_cli("finalize", "--project", str(self.proj), "--no-validate")
        self.assertEqual(rc, 0, text)
        d = self.proj / "deliverables"
        files = sorted(p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file())
        print("\ndeliverables tree:\n  " + "\n  ".join(files))
        for f in ("model.json", "report.html", "summary.json", "hise/UniversalCompressor.h",
                  "hise/universal_compressor.h", "hise/universal_compressor.xml",
                  "hise/universal_compressor.node.json"):
            self.assertIn(f, files)
        summ = json.loads((d / "summary.json").read_text())
        self.assertEqual(summ["knob_laws"], "not yet implemented")
        self.assertTrue(summ["export"]["ok"])
        rows = {r["id"]: r for r in summ["takes"]}
        self.assertEqual({"ref", "atk_3", "dist_in", "dist_out", "screen"} - set(rows), set())
        for tid in ("ref", "atk_3", "dist_in", "dist_out", "screen"):
            r = rows[tid]
            self.assertTrue(r["ok"], (tid, r))
            for k in ("id", "settings", "key_results", "analysis", "ok", "probe"):
                self.assertIn(k, r)
            self.assertTrue((self.proj / r["analysis"] / "take_summary.json").exists())
        self.assertFalse(rows["atk_bad"]["ok"])
        self.assertTrue(rows["ref"]["reference"])
        self.assertIn("rise_ms_6dB", rows["atk_3"]["key_results"])
        self.assertTrue(rows["dist_in"]["key_results"]["bypass_used"])
        self.assertEqual(rows["screen"]["key_results"]["verdict"], "none")
        self.assertEqual(summ["memory"]["verdict"], "none")
        self.assertEqual(summ["memory"]["screens"]["screen"]["verdict"], "none")
        rep_html = (d / "report.html").read_text(encoding="utf-8")
        self.assertIn("<h2>Release memory</h2>", rep_html)
        self.assertIn("Recovery: short vs long burst", rep_html)
        self.assertIn("Recovery: rested vs after the hit", rep_html)
        self.assertLess(rep_html.index("Release memory"), rep_html.index("<h2>Model</h2>"))
        self.assertFalse(summ["all_ok"])           # the bad take
        self.assertEqual(res["takes"], len(summ["takes"]))
        m = json.loads((d / "model.json").read_text())
        self.assertAlmostEqual(m["ratio"], UNIT["ratio"], delta=0.5)
        # a second run analyses nothing new
        rc, text, res2 = run_cli("finalize", "--project", str(self.proj), "--no-validate")
        self.assertEqual(rc, 0)
        self.assertEqual(res2["analysed"], 0)

    def test_5_export_refused_is_recorded(self):
        def refuse(*a, **k):
            raise ValueError("export does not support release_mode 'opto'")
        d = self.proj / "deliverables"
        self.assertTrue((d / "hise" / "UniversalCompressor.h").exists())   # from test_4
        (d / "model_old.json").write_text("{}")
        (d / "report_old.html").write_text("x")
        (d / "hise_old").mkdir()
        (d / "hise_old" / "x.h").write_text("x")
        with mock.patch("complens.export.write_hise_export", refuse):
            rc, text, res = run_cli("finalize", "--project", str(self.proj), "--no-validate")
        self.assertEqual(rc, 0, text)
        summ = json.loads((self.proj / "deliverables" / "summary.json").read_text())
        self.assertFalse(summ["export"]["ok"])
        self.assertIn("opto", summ["export"]["reason"])
        self.assertTrue((self.proj / "deliverables" / "model.json").exists())
        self.assertTrue((self.proj / "deliverables" / "report.html").exists())
        self.assertFalse(res["export_ok"])
        self.assertFalse((d / "hise").exists(), "stale export must be removed")
        for stale in ("model_old.json", "report_old.html", "hise_old"):
            self.assertFalse((d / stale).exists(), stale)

    def test_6_finalize_without_reference_fails(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "takes").mkdir()
            rc, text, res = run_cli("finalize", "--project", str(p))
            self.assertEqual(rc, 1)
            self.assertFalse(res["ok"])
            rc, text, res = run_cli("analyze-take", "--project", str(p), "--take", "nothing")
            self.assertEqual(rc, 1)


class BypassAndProjectTests(unittest.TestCase):
    """dist_out checks, re-analysis rules, relative paths, missing files, modes, pilot."""

    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        cls.root = Path(cls.td.name)
        from complens.model import save_params
        cls.model = cls.root / "model.json"
        save_params(CompressorParams(**UNIT), cls.model)
        sp = cls.root / "sp"
        we.make_session_probes(cls.model, sp, SR, ["distortion"], 4000.0, log=lambda m: None)
        cls.sp = sp
        cls.wav, cls.man = sp / "distortion" / "probe.wav", sp / "distortion" / "probe.json"
        cls.proj = cls.root / "p"
        cls.proj.mkdir()
        base = {"release_behaviour": "fixed", "release_s": 0.1, "attack_ms": 1, "ratio": 4,
                "compressor": "in"}
        cls.base = base
        # relative probe paths (resolved against the project folder)
        rwav = os.path.relpath(cls.wav, cls.proj)
        rman = os.path.relpath(cls.man, cls.proj)
        cls.d_in = add_take(cls.proj, 1, "dist_in", "distortion", Path(rwav), Path(rman), base) \
            if False else cls._take(cls.proj, 1, "dist_in", rwav, rman, base, bypass=False)
        cls.d_out = cls._take(cls.proj, 2, "dist_out", rwav, rman, dict(base, compressor="out"),
                              bypass=True)

    @classmethod
    def _take(cls, proj, n, tid, rwav, rman, settings, bypass):
        d = proj / "takes" / f"{n:02d}_{tid}"
        d.mkdir(parents=True, exist_ok=True)
        render_take(cls.wav, d / "recorded.wav", bypass=bypass)
        (d / "take.json").write_text(json.dumps({
            "id": tid, "probe": "distortion", "probe_wav": rwav.replace("\\", "/"),
            "probe_manifest": rman.replace("\\", "/"), "settings": settings}))
        return d

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def summary(self, d):
        return json.loads((d / "analysis" / "take_summary.json").read_text())

    def test_1_good_pair_with_relative_paths(self):
        rc, text, res = run_cli("analyze-take", "--project", str(self.proj), "--take", str(self.d_out))
        self.assertEqual(rc, 0, text)
        self.assertTrue(self.summary(self.d_out)["ok"])
        rc, text, res = run_cli("analyze-take", "--project", str(self.proj), "--take", str(self.d_in))
        self.assertEqual(rc, 0, text)
        s = self.summary(self.d_in)
        self.assertTrue(s["ok"] and s["bypass_used"])

    def test_2_silent_bypass_is_flagged(self):
        x, sr = read_wav(self.d_out / "recorded.wav")
        write_wav(self.d_out / "recorded.wav", np.zeros_like(x), sr, bit_depth=32)
        rc, text, res = run_cli("analyze-take", "--project", str(self.proj), "--take", str(self.d_out))
        self.assertEqual(rc, 2, text)
        s = self.summary(self.d_out)
        self.assertFalse(s["ok"])
        self.assertTrue(any("marker" in r or "silent" in r for r in s["reasons"]), s["reasons"])
        # dist_in warns and falls back to the single-take analysis
        rc, text, res = run_cli("analyze-take", "--project", str(self.proj), "--take", str(self.d_in))
        self.assertEqual(rc, 0, text)
        s = self.summary(self.d_in)
        self.assertTrue(s["ok"])
        self.assertFalse(s["bypass_used"])
        self.assertTrue(any("ignored" in w for w in s["warnings"]), s["warnings"])
        # not re-analysed again while nothing changed
        tj = json.loads((self.d_in / "take.json").read_text())
        self.assertFalse(we._needs_analysis(self.proj, self.d_in, tj))

    def test_3_silent_carriers_with_markers(self):
        # markers present but the carriers are 80 dB down: far below the compressor-in take
        x, sr = read_wav(self.d_out / "recorded.wav")
        render_take(self.wav, self.d_out / "recorded.wav", bypass=True)
        y, _ = read_wav(self.d_out / "recorded.wav")
        man = json.loads(self.man.read_text())
        a = int((man["markers"]["start"]["samples"][1] + 0.5 * SR) + LATENCY)
        b = int(man["markers"]["end"]["samples"][0] + LATENCY - 0.5 * SR)
        y[a:b] *= 1e-4
        write_wav(self.d_out / "recorded.wav", y, SR, bit_depth=32)
        rc, text, res = run_cli("analyze-take", "--project", str(self.proj), "--take", str(self.d_out))
        self.assertEqual(rc, 2, text)
        self.assertTrue(any("silent" in r or "below" in r for r in self.summary(self.d_out)["reasons"]))

    def test_4_retaken_bypass_triggers_reanalysis(self):
        tj = json.loads((self.d_in / "take.json").read_text())
        render_take(self.wav, self.d_out / "recorded.wav", bypass=True)    # good again, newer
        os.utime(self.d_out / "recorded.wav", (time.time() + 5, time.time() + 5))
        self.assertTrue(we._needs_analysis(self.proj, self.d_in, tj))
        rc, text, res = run_cli("analyze-take", "--project", str(self.proj), "--take", str(self.d_in))
        self.assertTrue(self.summary(self.d_in)["bypass_used"])

    def test_5_missing_files_write_a_failed_summary(self):
        d = self.proj / "takes" / "07_x"
        d.mkdir()
        (d / "take.json").write_text(json.dumps({
            "id": "x", "probe": "attack", "probe_wav": "nope/probe.wav",
            "probe_manifest": "nope/probe.json"}))
        (d / "recorded.wav").write_bytes(b"")
        rc, text, res = run_cli("analyze-take", "--project", str(self.proj), "--take", str(d))
        self.assertEqual(rc, 1)
        s = self.summary(d)
        self.assertFalse(s["ok"])
        self.assertEqual(s["error_kind"], "missing_file")
        tj = json.loads((d / "take.json").read_text())
        self.assertTrue(we._needs_analysis(self.proj, d, tj))      # finalize retries it
        d2 = self.proj / "takes" / "08_y"
        d2.mkdir()
        (d2 / "take.json").write_text(json.dumps({
            "id": "y", "probe": "attack", "probe_wav": str(self.wav),
            "probe_manifest": str(self.man)}))
        rc, text, res = run_cli("analyze-take", "--project", str(self.proj), "--take", str(d2))
        self.assertEqual(rc, 1)
        self.assertFalse(self.summary(d2)["ok"])

    def test_6_reference_model_follows_plan_order(self):
        proj = self.root / "modes"
        for n, (slug, mode) in enumerate((("alpha", "Alpha"), ("zed", "Zed")), 1):
            d = proj / "takes" / f"{n:02d}_ref_{slug}"
            (d / "analysis").mkdir(parents=True)
            (d / "analysis" / "model.json").write_text(json.dumps({"tag": slug}))
        (proj / "plan.json").write_text(json.dumps({"takes": [
            {"id": "ref_zed", "mode": "Zed", "reference": True},
            {"id": "ref_alpha", "mode": "Alpha", "reference": True}]}))
        self.assertEqual(we._plan_modes(proj), ["Zed", "Alpha"])
        we._publish_reference_model(proj, proj / "takes" / "01_ref_alpha",
                                    proj / "takes" / "01_ref_alpha" / "analysis", "Alpha")
        self.assertFalse((proj / "reference_model.json").exists())     # Alpha is not first in plan
        self.assertTrue((proj / "reference_model_alpha.json").exists())
        we._publish_reference_model(proj, proj / "takes" / "02_ref_zed",
                                    proj / "takes" / "02_ref_zed" / "analysis", "Zed")
        self.assertEqual(json.loads((proj / "reference_model.json").read_text())["tag"], "zed")
        self.assertTrue((proj / "reference_model_zed.json").exists())

    def test_7_session_probes_per_mode(self):
        proj = self.root / "modes2"
        proj.mkdir()
        (proj / "plan.json").write_text(json.dumps({"takes": [
            {"id": "ref_normal", "mode": "Normal"}, {"id": "ref_fast_mode", "mode": "Fast Mode"}]}))
        rc, text, res = run_cli("make-session-probes", "--project", str(proj), "--kinds", "attack",
                                "--sr", "16000")
        self.assertEqual(rc, 1)                       # no reference models yet
        shutil.copy2(self.model, proj / "reference_model_normal.json")
        shutil.copy2(self.model, proj / "reference_model_fast_mode.json")
        rc, text, res = run_cli("make-session-probes", "--project", str(proj), "--kinds", "attack",
                                "--sr", "16000")
        self.assertEqual(rc, 0, text)
        for slug in ("normal", "fast_mode"):
            lib = json.loads((proj / "session_probes" / slug / "library.json").read_text())
            self.assertIn("attack", lib["probes"])
            self.assertTrue((proj / "session_probes" / slug / "attack" / "probe.wav").exists())
        self.assertEqual([x["mode"] for x in res["libraries"]], ["Normal", "Fast Mode"])
        # no modes: session_probes/ directly, from reference_model.json
        proj3 = self.root / "nomodes"
        proj3.mkdir()
        shutil.copy2(self.model, proj3 / "reference_model.json")
        rc, text, res = run_cli("make-session-probes", "--project", str(proj3), "--kinds", "attack",
                                "--sr", "16000")
        self.assertEqual(rc, 0, text)
        self.assertTrue((proj3 / "session_probes" / "library.json").exists())

    def test_8_pilot_is_chosen_from_the_model(self):
        from complens.model import save_params
        m = self.root / "quiet.json"
        save_params(CompressorParams(threshold_db=-48.0, ratio=4.0, attack_ms=1.0,
                                     release_ms=100.0), m)
        rc, text, res = run_cli("make-session-probes", "--model", str(m), "--out",
                                str(self.root / "pilot"), "--kinds", "dynamics", "--sr", "16000")
        self.assertEqual(rc, 0, text)
        self.assertLess(res["pilot_db"], -45.0)
        self.assertIn("pilot", text)
        lib = json.loads((self.root / "pilot" / "library.json").read_text())
        self.assertEqual(lib["probes"]["dynamics"]["pilot_db"], res["pilot_db"])
        man = json.loads((self.root / "pilot" / "dynamics" / "dynamics.json").read_text())
        self.assertEqual(man["config"]["pilot_db"] if "config" in man else res["pilot_db"],
                         res["pilot_db"])
        # an explicit override is used as given
        rc, text, res2 = run_cli("make-session-probes", "--model", str(m), "--out",
                                 str(self.root / "pilot2"), "--kinds", "dynamics", "--sr", "16000",
                                 "--pilot-db", "-70")
        self.assertEqual((rc, res2["pilot_db"]), (0, -70.0))
        # a bad explicit override is an error, not silently replaced
        rc, text, res3 = run_cli("make-session-probes", "--model", str(m), "--out",
                                 str(self.root / "pilot3"), "--kinds", "dynamics", "--sr", "16000",
                                 "--pilot-db", "-30")
        self.assertEqual(rc, 1)


class ProbeRevisionSyncTests(unittest.TestCase):
    """The wizard's copies (ProbeLibrary.h kLibraryVersion, ProbeLibrary::revisionOf) agree with the engine."""
    SRC = Path(__file__).resolve().parents[2] / "wizard" / "Source"

    def test_library_version_matches(self):
        import re
        h = (self.SRC / "ProbeLibrary.h").read_text(encoding="utf-8")
        m = re.search(r"kLibraryVersion\s*=\s*(\d+)", h)
        self.assertIsNotNone(m)
        self.assertEqual(int(m.group(1)), we.LIBRARY_VERSION)

    def test_revision_table_matches(self):
        import re
        cpp = (self.SRC / "ProbeLibrary.cpp").read_text(encoding="utf-8")
        body = cpp[cpp.index("ProbeLibrary::revisionOf"):]
        body = body[:body.index("return { 1,")]
        table = {}
        for ids, ver, change, rec in re.findall(
                r'if \(([^)]*)\)\s*return \{ (\d+), "([^"]*)", (true|false) \};', body):
            for pid in re.findall(r'"([^"]+)"', ids):
                table[pid] = (int(ver), change, rec == "true")
        self.assertEqual(table, we.PROBE_REVISIONS)
        for pid, (ver, _, _) in we.PROBE_REVISIONS.items():
            self.assertLessEqual(ver, we.LIBRARY_VERSION, pid)
            # a changed library probe lives in a versioned folder so old takes keep their file
            if pid in we.LIBRARY_DIRS:
                self.assertTrue(we.LIBRARY_DIRS[pid].endswith(f"_v{ver}"), pid)


if __name__ == "__main__":
    unittest.main()
