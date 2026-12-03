"""Tests for the release-memory screen: probe, verdict, synthetic validation and the plan
rules that depend on the verdicts (unittest, numpy only).

The synthetic validation renders the screen probe through the complens compressor model
(calibrated to about 10 dB gain reduction at the -18 dBFS calibration tone) with:
  (a) a plain single-release model                        -> expected: none
  (b) an opto model (exposure memory) and an auto model   -> expected: memory
  (c) a fixed dual-release model (fast + slow, no state)  -> reported, see the test
"""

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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from complens import memory_screen as ms  # noqa: E402
from complens import wizard_engine as we  # noqa: E402
from complens.audio import write_wav  # noqa: E402
from complens.dynamics_probe import LevelPlanner  # noqa: E402
from complens.model import CompressorParams, UniversalCompressor  # noqa: E402
from test_wizard_engine import (SR, la2a_questionnaire, make_plan, run_cli,  # noqa: E402
                                ssl_questionnaire)

CAL = we.CAL_LEVEL_DB


def calibrated(**kw) -> CompressorParams:
    """A model whose steady GR at the calibration tone (-18 dBFS RMS sine) is 10 dB."""
    d = dict(threshold_db=-24.0, ratio=4.0, knee_db=6.0, detector="peak", detector_release_ms=5.0,
             attack_ms=5.0, release_ms=100.0)
    d.update(kw)
    p = CompressorParams(**d)
    lo, hi = -60.0, 0.0
    for _ in range(40):
        p.threshold_db = 0.5 * (lo + hi)
        if LevelPlanner(p, SR).gr_at(CAL) > 10.0:
            lo = p.threshold_db
        else:
            hi = p.threshold_db
    return p


MODELS = {
    "single (fixed 100 ms)": dict(release_mode="single", release_ms=100.0),
    "dual (50 ms + 2 s, fixed split)": dict(release_mode="dual", release_fast_ms=50.0,
                                           release_slow_ms=2000.0, release_fast_fraction=0.5),
    "auto (60 ms / 2 s, GR memory)": dict(release_mode="auto", release_fast_ms=60.0,
                                          release_slow_ms=2000.0, release_memory_ms=500.0,
                                          release_auto_depth=0.8),
    # stateless, but the detector (not the gain smoother) sets a slow release in the linear
    # domain: recovery from a deeper burst starts deeper (t90 is depth dependent, band time is not)
    "stateless lin. detector 1000 ms": dict(release_mode="single", release_ms=1.0,
                                            detector_release_ms=1000.0),
    "stateless lin. detector 300 ms": dict(release_mode="single", release_ms=1.0,
                                           detector_release_ms=300.0),
    "opto (3 cells, dose)": dict(release_mode="opto", opto_weights=[0.5, 0.3, 0.2],
                                 opto_charge_ms=[10, 60, 400], opto_release_ms=[60, 500, 4000],
                                 opto_dose_k=1.0),
}


class ProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audio, cls.man = ms.build_screen_probe(SR, CAL, markers=True)

    def test_duration_and_markers(self):
        self.assertLessEqual(self.man["duration"], 75.0)
        self.assertEqual(self.audio.shape, (int(round(self.man["duration"] * SR)), 1))
        self.assertIn("markers", self.man)
        self.assertLess(float(np.max(np.abs(self.audio))), 1.0)

    def test_levels_relative_to_cal(self):
        seg = {s["id"]: s for s in self.man["segments"]}
        by_kind = lambda k: [s for s in self.man["segments"] if s["kind"] == k]  # noqa: E731
        bursts = by_kind("burst")
        self.assertEqual([(s["duration"], s["level_db"]) for s in bursts], [(0.1, CAL), (5.0, CAL)])
        hit = by_kind("hard_burst")[0]
        self.assertEqual((hit["duration"], hit["level_db"]), (3.0, CAL + 6.0))
        probes = by_kind("probe_burst")
        self.assertEqual([(s["duration"], s["level_db"]) for s in probes],
                         [(0.2, CAL - 6.0), (0.2, CAL - 6.0)])
        gap = by_kind("pilot_gap")[0]
        self.assertEqual(gap["duration"], 0.5)
        self.assertAlmostEqual(gap["level_db"], CAL - 27.0)
        # long burst tail >= 12 s; the hit is followed by gap then the same probe burst
        tails = by_kind("tail")
        self.assertGreaterEqual(tails[2]["duration"], 12.0)
        order = [s["kind"] for s in self.man["segments"]
                 if s["kind"] in ("hard_burst", "pilot_gap", "probe_burst")]
        self.assertEqual(order, ["probe_burst", "hard_burst", "pilot_gap", "probe_burst"])
        self.assertEqual(len(seg), len(self.man["segments"]))

    def test_burst_rms_matches_level(self):
        sr = SR
        b = [s for s in self.man["segments"] if s["kind"] == "burst"][1]    # the 5 s burst
        a = int(round((b["start"] + 1.0) * sr))
        x = self.audio[a:a + sr, 0].astype(np.float64)
        self.assertAlmostEqual(20 * np.log10(np.sqrt(np.mean(x ** 2))), CAL, delta=0.05)

    def test_library_entry(self):
        with tempfile.TemporaryDirectory() as td:
            res = we.make_library(Path(td) / "lib", 16000, log=lambda m: None)
            lib = json.loads((Path(td) / "lib" / "library.json").read_text())
            e = lib["probes"]["screen"]
            self.assertEqual((e["kind"], e["manifest"]), ("screen", "screen/screen.json"))
            self.assertLessEqual(e["duration_s"], 75.0)
            self.assertIn("screen", res["probes"])
            # an old (version 1) library is not up to date
            lib["library_version"] = 1
            (Path(td) / "lib" / "library.json").write_text(json.dumps(lib))
            self.assertFalse(we._library_complete(Path(td) / "lib", 16000))


class VerdictTests(unittest.TestCase):
    def test_rules(self):
        v = lambda *a: ms.screen_verdict(*a)[0]  # noqa: E731
        self.assertEqual(v(1.0, 1.0, 0.0), "none")
        self.assertEqual(v(1.19, 1.19, 0.19), "none")
        self.assertEqual(v(1.5, 1.0, 0.0), "memory")
        self.assertEqual(v(1.0, 1.5, 0.0), "memory")
        self.assertEqual(v(1.0, 1.0, 0.5), "memory")
        self.assertEqual(v(1.49, 1.0, 0.0), "inconclusive")
        self.assertEqual(v(1.0, 1.2, 0.0), "inconclusive")
        self.assertEqual(v(1.0, 1.0, 0.2), "inconclusive")
        self.assertEqual(v(1.0, 1.0, 0.49), "inconclusive")
        # a metric that could not be measured never gives "none"
        self.assertEqual(v(None, 1.0, 0.0), "inconclusive")
        self.assertEqual(v(None, 2.0, 0.0), "memory")
        self.assertEqual(v(None, None, None), "inconclusive")


class SyntheticValidationTests(unittest.TestCase):
    """Render the screen probe through the model and analyse it (about 6 s per model)."""

    results: dict = {}

    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        out = Path(cls.td.name)
        wav, js, man = ms.write_screen_probe(out / "screen", SR, CAL, markers=True)
        audio, _ = ms.build_screen_probe(SR, CAL, markers=True)
        for name, kw in MODELS.items():
            p = calibrated(**kw)
            y, _ = UniversalCompressor(p, SR, 1).process(audio.astype(np.float64), record_gr=True)
            proc = out / (name.split()[0] + ".wav")
            write_wav(proc, y[:, :1], SR)
            cls.results[name] = ms.analyze_screen(wav, proc, js)
        lines = ["", "screen metrics on synthetic models (cal level -18 dBFS, ~10 dB GR):",
                 f"  {'model':<34}{'dur ratio':>10}{'hist ratio':>11}{'resid dB':>10}  verdict"]
        for name, r in cls.results.items():
            f = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
            lines.append(f"  {name:<34}{f(r['duration_ratio']):>10}{f(r['history_ratio']):>11}"
                         f"{f(r['residual_diff_db']):>10}  {r['verdict']}")
        print("\n".join(lines))

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def r(self, key: str) -> dict:
        return next(v for k, v in self.results.items() if k.startswith(key))

    def test_calibration_gives_about_10_db(self):
        for name, r in self.results.items():
            self.assertAlmostEqual(r["cells"]["long"]["end_gr_db"], 10.0, delta=1.0, msg=name)

    def test_single_release_is_none(self):
        r = self.r("single")
        self.assertEqual(r["verdict"], "none")
        self.assertAlmostEqual(r["duration_ratio"], 1.0, delta=0.05)
        self.assertAlmostEqual(r["history_ratio"], 1.0, delta=0.05)
        self.assertLess(r["residual_diff_db"], 0.05)
        # t90 of a 100 ms exponential is 100 ms * ln(10) = 230 ms
        self.assertAlmostEqual(r["t90_ms"]["short"], 230.0, delta=15.0)

    def test_opto_is_memory(self):
        r = self.r("opto")
        self.assertEqual(r["verdict"], "memory")
        self.assertGreaterEqual(r["duration_ratio"], ms.MEMORY_RATIO)
        self.assertGreaterEqual(r["history_ratio"], ms.MEMORY_RATIO)
        self.assertGreaterEqual(r["residual_diff_db"], ms.MEMORY_RESIDUAL_DB)

    def test_auto_is_memory(self):
        # the auto model's slow-release weight follows the recent GR (500 ms memory): it
        # shows in the history pair (hit then probe), not in short vs 5 s (both saturate it)
        r = self.r("auto")
        self.assertEqual(r["verdict"], "memory")
        self.assertGreaterEqual(r["history_ratio"], ms.MEMORY_RATIO)
        self.assertAlmostEqual(r["duration_ratio"], 1.0, delta=0.1)

    def test_stateless_linear_detector_is_none(self):
        for key in ("stateless lin. detector 1000", "stateless lin. detector 300"):
            r = self.r(key)
            self.assertEqual(r["verdict"], "none", key)
            self.assertAlmostEqual(r["duration_ratio"], 1.0, delta=0.05)
            self.assertAlmostEqual(r["history_ratio"], 1.0, delta=0.05)

    def test_dual_fixed_split(self):
        # A dual model is two parallel exponentials: the duration ratio is 1 and the residual
        # difference ~0, but after a hard hit the fast part has decayed during the gap while
        # the slow part has not, so the mix that recovers under the probe burst differs from
        # the rested one. The band time grows (about 1.35x with the 0.8G-0.1G band): a genuine
        # history dependence of a two-state release. It lands in the inconclusive band, which
        # plans like memory (main_long + a required dynamics take).
        r = self.r("dual")
        self.assertAlmostEqual(r["duration_ratio"], 1.0, delta=0.05)
        self.assertLess(r["residual_diff_db"], 0.05)
        self.assertGreaterEqual(r["history_ratio"], ms.NONE_RATIO)
        self.assertIn(r["verdict"], ("memory", "inconclusive"))

    def test_low_gr_guard(self):
        # threshold far too high: every cell reaches < 1 dB GR -> inconclusive and a warning
        audio, _ = ms.build_screen_probe(SR, CAL, markers=True)
        p = calibrated(release_mode="single", release_ms=100.0)
        p.threshold_db += 12.0
        y, _ = UniversalCompressor(p, SR, 1).process(audio.astype(np.float64))
        wav, js = Path(self.td.name) / "screen" / "probe.wav", Path(self.td.name) / "screen" / "screen.json"
        proc = Path(self.td.name) / "low.wav"
        write_wav(proc, y[:, :1], SR)
        r = ms.analyze_screen(wav, proc, js)
        self.assertEqual(r["verdict"], "inconclusive", r)
        self.assertTrue(r["low_gr_cells"])
        self.assertTrue(any("only reached" in w and "recalibrate" in w for w in r["warnings"]))

    def test_analysis_outputs(self):
        for r in self.results.values():
            self.assertEqual(set(r["curves"]), {"short", "long", "rested", "hit"})
            for c in r["curves"].values():
                self.assertGreater(len(c["t_s"]), 50)
                self.assertGreaterEqual(min(c["t_s"]), 0.0)
            self.assertEqual(r["kind"], ms.KIND)
            fields = ms.screen_fields(r)
            self.assertEqual(set(fields), {"verdict", "duration_ratio", "history_ratio",
                                           "residual_diff_db"})


# ---------------------------------------------------------------------------
# plan rules
# ---------------------------------------------------------------------------

def set_status(project: Path, tid: str, status: str) -> None:
    pj = project / "project.json"
    data = json.loads(pj.read_text()) if pj.exists() else {}
    data.setdefault("takes", {})[tid] = {"status": status}
    pj.write_text(json.dumps(data))


def fake_screen(project: Path, n: int, tid: str, verdict: str, ok: bool = True,
                status: str = "done", ms_ok: bool = True) -> None:
    d = project / "takes" / f"{n:02d}_{tid}" / "analysis"
    d.mkdir(parents=True, exist_ok=True)
    (d / "memory_screen.json").write_text(json.dumps({
        "kind": ms.KIND, "verdict": verdict, "duration_ratio": 2.0 if verdict == "memory" else 1.0,
        "history_ratio": 1.0, "residual_diff_db": 0.0, "curves": {}, "ok": ms_ok}))
    (d / "take_summary.json").write_text(json.dumps({"ok": ok, "fields": {}}))
    if status:
        set_status(project, tid, status)


def plan_in_project(proj: Path, q: dict) -> dict:
    pj = proj / "project.json"
    data = json.loads(pj.read_text()) if pj.exists() else {}
    data["questionnaire"] = q
    pj.write_text(json.dumps(data))
    rc, text, res = run_cli("plan", "--questionnaire", str(proj / "project.json"),
                            "--out", str(proj / "plan.json"))
    assert rc == 0, text
    return json.loads((proj / "plan.json").read_text())


def by_id(plan: dict) -> dict:
    return {t["id"]: t for t in plan["takes"]}


class PlanScreenTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.proj = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()

    def test_before_screens(self):
        plan = plan_in_project(self.proj, la2a_questionnaire())
        t = by_id(plan)
        self.assertEqual([x["id"] for x in plan["takes"]][:3], ["screen", "ref", "dyn_opto"])
        self.assertEqual(t["screen"]["probe"], "screen")
        self.assertEqual(t["screen"]["phase"], 1)
        self.assertEqual(t["screen"]["purpose"], "release memory screen")
        self.assertEqual(t["screen"]["settings"], t["ref"]["settings"])
        self.assertEqual([x["id"] for x in plan["takes"] if x["sets_threshold"]], ["screen"])
        self.assertTrue(all(x["sets_threshold"] is False for x in plan["takes"][1:]))
        self.assertTrue(t["ref"]["reference"] and not t["screen"]["reference"])
        self.assertEqual(plan["replan_after"], ["screen"])
        self.assertEqual(plan["screen_verdicts"], {})
        # today's behaviour: opto-only reference on main_long, dynamics required
        self.assertEqual(t["ref"]["probe"], "main_long")
        self.assertFalse(t["dyn_opto"]["optional"])

    def test_ssl_like_has_screen_and_screen_auto(self):
        plan = plan_in_project(self.proj, ssl_questionnaire())
        t = by_id(plan)
        self.assertEqual([x["id"] for x in plan["takes"]][:3], ["screen", "screen_auto", "ref"])
        self.assertEqual(t["screen"]["settings"], t["ref"]["settings"])
        self.assertEqual(t["screen_auto"]["settings"]["release_behaviour"], "auto")
        self.assertNotIn("release_s", t["screen_auto"]["settings"])
        self.assertEqual(plan["replan_after"], ["screen", "screen_auto"])
        self.assertTrue(t["screen"]["sets_threshold"])
        self.assertFalse(t["screen_auto"]["sets_threshold"])
        self.assertEqual(t["ref"]["probe"], "main")
        self.assertFalse(t["dyn_auto"]["optional"])
        self.assertNotIn("dyn_r0.1", t)

    def test_memory_verdict(self):
        q = la2a_questionnaire()
        fake_screen(self.proj, 1, "screen", "memory")
        plan = plan_in_project(self.proj, q)
        t = by_id(plan)
        self.assertEqual(t["ref"]["probe"], "main_long")
        self.assertFalse(t["dyn_opto"]["optional"])
        self.assertEqual(plan["screen_verdicts"]["screen"]["verdict"], "memory")
        self.assertEqual(plan["screen_verdicts"]["screen"]["duration_ratio"], 2.0)
        self.assertEqual(set(plan["screen_verdicts"]["screen"]),
                         {"verdict", "duration_ratio", "history_ratio", "residual_diff_db"})

    def test_none_verdict(self):
        fake_screen(self.proj, 1, "screen", "none")
        plan = plan_in_project(self.proj, la2a_questionnaire())
        t = by_id(plan)
        self.assertEqual(t["ref"]["probe"], "main")
        self.assertTrue(t["dyn_opto"]["optional"])
        self.assertEqual(t["dyn_opto"]["purpose"], "no memory detected - tick to measure anyway")
        self.assertIs(t["dyn_opto"]["default_selected"], False)
        self.assertEqual([x["id"] for x in plan["takes"] if not x["default_selected"]], ["dyn_opto"])
        self.assertEqual(plan["screen_verdicts"]["screen"]["verdict"], "none")

    def test_inconclusive_is_like_memory(self):
        fake_screen(self.proj, 1, "screen", "inconclusive")
        t = by_id(plan_in_project(self.proj, la2a_questionnaire()))
        self.assertEqual(t["ref"]["probe"], "main_long")
        self.assertFalse(t["dyn_opto"]["optional"])

    def test_per_behaviour_verdicts_on_ssl(self):
        # fixed reference without memory, auto with memory
        fake_screen(self.proj, 1, "screen", "none")
        fake_screen(self.proj, 2, "screen_auto", "memory")
        t = by_id(plan_in_project(self.proj, ssl_questionnaire()))
        self.assertEqual(t["ref"]["probe"], "main")
        self.assertFalse(t["dyn_auto"]["optional"])
        self.assertNotIn("dyn_r0.1", t)
        # fixed reference with memory: dyn_r<ref release> is required, dynamics_on_fixed is off
        fake_screen(self.proj, 1, "screen", "memory")
        fake_screen(self.proj, 2, "screen_auto", "none")
        t = by_id(plan_in_project(self.proj, ssl_questionnaire()))
        self.assertEqual(t["ref"]["probe"], "main_long")
        self.assertEqual(t["dyn_r0.1"]["probe"], "dynamics")
        self.assertFalse(t["dyn_r0.1"]["optional"])
        self.assertEqual(t["dyn_r0.1"]["settings"]["release_s"], 0.1)
        self.assertTrue(t["dyn_auto"]["optional"])
        self.assertEqual(t["dyn_auto"]["purpose"], "no memory detected - tick to measure anyway")
        # with dynamics_on_fixed the longest release stays as an optional take
        q = ssl_questionnaire(optional={"dynamics_on_fixed": True})
        t = by_id(plan_in_project(self.proj, q))
        self.assertFalse(t["dyn_r0.1"]["optional"])
        self.assertTrue(t["dyn_r1.2"]["optional"])
        self.assertIs(t["dyn_r1.2"]["default_selected"], True)   # optional, but not for "none"

    def test_done_takes_keep_their_entries(self):
        q = ssl_questionnaire()
        first = plan_in_project(self.proj, q)
        old = by_id(first)
        for tid in ("screen", "screen_auto", "ref"):
            set_status(self.proj, tid, "done")
        set_status(self.proj, "rel_0.3", "failed")
        fake_screen(self.proj, 1, "screen", "memory")
        fake_screen(self.proj, 2, "screen_auto", "memory")
        new_plan = plan_in_project(self.proj, q)
        new = by_id(new_plan)
        for tid in ("screen", "screen_auto", "ref"):
            a, b = dict(old[tid]), dict(new[tid])
            a.pop("index"), b.pop("index")
            self.assertEqual(a, b, tid)
        # probe-only change: ref was recorded with main, the verdict now says main_long; the
        # old entry (main) is kept because the settings did not change
        self.assertEqual(old["ref"]["probe"], "main")
        self.assertEqual(new["ref"]["probe"], "main")
        self.assertIn("dyn_r0.1", new)
        self.assertEqual([t["index"] for t in new_plan["takes"]],
                         list(range(1, len(new_plan["takes"]) + 1)))
        self.assertEqual(set(old) - set(new), set())

    def test_done_take_with_changed_settings_is_replaced(self):
        q = ssl_questionnaire()
        old = by_id(plan_in_project(self.proj, q))
        for tid in ("screen", "ref", "auto"):
            set_status(self.proj, tid, "done")
        q2 = json.loads(json.dumps(q))
        q2["reference"]["release"] = 0.3
        new = by_id(plan_in_project(self.proj, q2))
        self.assertEqual(old["ref"]["settings"]["release_s"], 0.1)
        self.assertEqual(new["ref"]["settings"]["release_s"], 0.3)      # not frozen at 0.1
        self.assertEqual(new["screen"]["settings"]["release_s"], 0.3)
        self.assertEqual(new["auto"]["settings"], old["auto"]["settings"])   # unchanged: kept
        self.assertIn("rel_0.1", new)

    def test_removed_behaviour_drops_done_take(self):
        q = ssl_questionnaire()
        plan_in_project(self.proj, q)
        for tid in ("screen", "screen_auto", "auto", "dyn_auto"):
            set_status(self.proj, tid, "done")
        q2 = json.loads(json.dumps(q))
        q2["release"]["auto"] = False
        plan = plan_in_project(self.proj, q2)
        for tid in ("screen_auto", "auto", "dyn_auto"):
            self.assertNotIn(tid, by_id(plan))
        self.assertEqual(plan["replan_after"], ["screen"])

    def test_verdict_needs_done_status_and_ok_analysis(self):
        q = la2a_questionnaire()
        # not done, or analysed not ok, or memory_screen.json marked not ok: no verdict
        for kw in (dict(status="analysing"), dict(status=""), dict(ok=False), dict(ms_ok=False)):
            proj = self.proj / ("c" + str(abs(hash(json.dumps(kw, sort_keys=True)))))
            proj.mkdir()
            fake_screen(proj, 1, "screen", "none", **kw)
            plan = plan_in_project(proj, q)
            self.assertEqual(plan["screen_verdicts"], {}, kw)
            self.assertEqual(by_id(plan)["ref"]["probe"], "main_long", kw)
            self.assertFalse(by_id(plan)["dyn_opto"]["optional"], kw)

    def test_modes(self):
        q = ssl_questionnaire(modes=["Normal", "Fast Mode"])
        fake_screen(self.proj, 1, "screen_normal", "memory")
        fake_screen(self.proj, 2, "screen_auto_normal", "none")
        fake_screen(self.proj, 3, "screen_fast_mode", "none")
        fake_screen(self.proj, 4, "screen_auto_fast_mode", "none")
        plan = plan_in_project(self.proj, q)
        t = by_id(plan)
        self.assertEqual(t["ref_normal"]["probe"], "main_long")
        self.assertEqual(t["ref_fast_mode"]["probe"], "main")
        self.assertIn("dyn_r0.1_normal", t)
        self.assertNotIn("dyn_r0.1_fast_mode", t)
        # all screens first, then the refs; every mode's screen sets that mode's threshold
        order = [x["id"] for x in plan["takes"]]
        self.assertEqual(order[:4], ["screen_normal", "screen_auto_normal",
                                    "screen_fast_mode", "screen_auto_fast_mode"])
        self.assertEqual([x["id"] for x in plan["takes"] if x["sets_threshold"]],
                         ["screen_normal", "screen_fast_mode"])
        self.assertEqual(plan["replan_after"], order[:4])
        self.assertEqual(set(plan["screen_verdicts"]), set(order[:4]))

    def test_bare_questionnaire_has_no_project(self):
        qp = self.proj / "q.json"
        qp.write_text(json.dumps(ssl_questionnaire()))
        fake_screen(self.proj, 1, "screen", "memory")      # ignored: not a project.json
        rc, text, res = run_cli("plan", "--questionnaire", str(qp), "--out", str(self.proj / "p.json"))
        self.assertEqual(rc, 0, text)
        self.assertEqual(res["screen_verdicts"], {})
        self.assertEqual(res["replan_after"], ["screen", "screen_auto"])

    def test_build_plan_api_estimates_screen_duration(self):
        plan = make_plan(ssl_questionnaire())
        self.assertAlmostEqual(by_id(plan)["screen"]["est_duration_s"], 73.6, delta=0.2)


if __name__ == "__main__":
    unittest.main()
