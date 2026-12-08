"""Partial-release evidence for the topology decision.

* the dynamics probe's release ladder (partial release: hold at a shallow level that still compresses,
  then the full release to the pilot): cells, levels, duration, peak,
* ``closed_loop_validation`` reports ``partial_*`` / ``full_*`` figures over the partial-release windows
  (ladder_b, step_down's step_b, random drops that end compressing) and the contrasting full releases,
* ``topology_dynamic_rmse`` pools them, ``decide_topology`` lets them decide when the whole take ties.

unittest, numpy only, quick.
"""

from __future__ import annotations

import dataclasses
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from complens import dynamics_probe as dp  # noqa: E402
from complens import opto_fit as of  # noqa: E402
from complens import wizard_engine as we  # noqa: E402
from complens.audio import read_wav  # noqa: E402
from complens.model import CompressorParams  # noqa: E402
from test_topology import lockin_trace  # noqa: E402

MODEL = CompressorParams(threshold_db=-30.0, ratio=4.0, knee_db=4.0, attack_ms=3.0, release_ms=60.0)


def ladder_segments(man):
    return [s for s in man["segments"] if s.get("group") == "ladder"]


class LadderProbeTests(unittest.TestCase):
    def check(self, cfg_factory, model, deep, mid, sr=8000):
        cfg = cfg_factory(sample_rate=sr, channels=1)
        audio, man = dp.build_dynamics_probe(cfg, model)
        self.assertLessEqual(float(np.max(np.abs(audio))), 1.0, "the probe clips")
        segs = ladder_segments(man)
        cells = []
        for s in segs:
            if s["cell"] not in cells:
                cells.append(s["cell"])
        self.assertEqual(cells, [f"ladder_d{deep:g}_r0", f"ladder_d{deep:g}_r1",
                                 f"ladder_d{mid:g}_r0", f"ladder_d{mid:g}_r1"])
        lv_sh = man["levels"]
        by_nom = {r["nominal_depth_db"]: r["level_db"] for r in lv_sh}
        for cid in cells:
            sc = [s for s in segs if s["cell"] == cid and s["kind"] != "rest"]
            self.assertEqual([s["kind"] for s in sc], ["ladder_a", "ladder_b", "tail"], cid)
            start = deep if f"d{deep:g}_" in cid else mid
            self.assertAlmostEqual(sc[0]["duration"], cfg.ladder_drive_s, places=3)
            self.assertAlmostEqual(sc[1]["duration"], cfg.ladder_hold_s, places=3)
            self.assertAlmostEqual(sc[2]["duration"], cfg.tail_s, places=3)
            self.assertAlmostEqual(sc[0]["level_db"], by_nom[start], places=6)
            self.assertAlmostEqual(sc[1]["level_db"], by_nom[cfg.shallow_depth], places=6)
            self.assertLess(sc[1]["level_db"], sc[0]["level_db"])
            self.assertGreater(sc[1]["level_db"], cfg.pilot_db + 10.0)
            self.assertEqual(sc[0]["nominal_depth_db"], start)
            self.assertEqual(sc[1]["nominal_depth_db"], cfg.shallow_depth)
            if model is not None:
                self.assertEqual(sc[0]["depth_db"], start)
                self.assertEqual(sc[1]["depth_db"], cfg.shallow_depth)
                self.assertGreater(sc[1]["depth_achieved_db"], cfg.shallow_depth - 0.1)
            else:
                self.assertIsNone(sc[1]["depth_db"])
        # the ladder follows the steps and precedes the transient bed
        order = [s["group"] for s in man["segments"] if s.get("group")]
        firsts = [order.index(g) for g in ("step", "ladder", "transient")]
        self.assertEqual(firsts, sorted(firsts))
        return man

    def test_reduced_with_and_without_model(self):
        for model in (MODEL, None):
            self.check(dp.DynamicsConfig.reduced_preset, model, 12.0, 6.0)

    def test_full_with_and_without_model(self):
        for model in (MODEL, None):
            self.check(dp.DynamicsConfig.full, model, 18.0, 12.0)

    def test_added_duration(self):
        for factory in (dp.DynamicsConfig.reduced_preset, dp.DynamicsConfig.full):
            cfg = factory(sample_rate=8000, channels=1)
            cfg0 = factory(sample_rate=8000, channels=1, ladder_repeats=0)
            d = dp.build_dynamics_probe(cfg, MODEL)[1]["duration"] - dp.build_dynamics_probe(cfg0, MODEL)[1]["duration"]
            self.assertAlmostEqual(d, 4 * (cfg.ladder_drive_s + cfg.ladder_hold_s + cfg.tail_s), delta=0.01)
            self.assertAlmostEqual(d, 96.0, delta=0.01)

    def test_start_equal_to_shallow_is_skipped(self):
        cfg = dp.DynamicsConfig.reduced_preset(sample_rate=8000, channels=1, mid_depth=3.0, shallow_depth=3.0)
        man = dp.build_dynamics_probe(cfg, MODEL)[1]
        self.assertEqual({s["cell"] for s in ladder_segments(man) if s["kind"] == "ladder_a"},
                         {"ladder_d12_r0", "ladder_d12_r1"})

    def test_written_probe_does_not_clip(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = dp.DynamicsConfig.reduced_preset(sample_rate=8000, channels=1)
            wav, js, man = dp.write_dynamics_probe(Path(td), cfg, MODEL, markers=True)
            audio, _ = read_wav(wav)
            self.assertLessEqual(float(np.max(np.abs(audio))), 1.0)
            self.assertTrue(any(s.get("group") == "ladder" for s in man["segments"]))

    def test_library_version_and_dir(self):
        self.assertEqual(we.LIBRARY_VERSION, 5)
        self.assertEqual(we.LIBRARY_DIRS["dynamics_generic"], "dynamics_generic_v5")
        self.assertEqual(we.LIBRARY_DIRS["main"], "main_v4")


class WindowTests(unittest.TestCase):
    P = -45.0
    PIECES = [(0.5, P, "initial_rest", "initial"),
              (2.0, -20.0, "ladder_a", "ladder"), (3.0, -28.0, "ladder_b", "ladder"), (2.0, P, "tail", "ladder"),
              (2.0, -20.0, "step_a", "step"), (3.0, -28.0, "step_b", "step"), (2.0, P, "tail", "step"),
              (2.0, -28.0, "step_a", "step"), (3.0, -20.0, "step_b", "step"), (2.0, P, "tail", "step"),
              (1.0, -20.0, "random_seq", "random"), (0.5, -28.0, "random_seq", "random"),     # partial drop
              (1.0, -26.0, "random_seq", "random"),                                            # drop of 2 dB: neither
              (1.0, -20.0, "random_seq", "random"), (1.0, P, "random_seq", "random"),         # full drop
              (1.0, P, "tail", "random")]

    def trace(self, tmp):
        tr, wav, ge = lockin_trace(MODEL, self.PIECES, tmp)
        tr.seg_cell[4], tr.seg_cell[5], tr.seg_cell[6] = "step_down", "step_down", "step_down"
        tr.seg_cell[7], tr.seg_cell[8], tr.seg_cell[9] = "step_up", "step_up", "step_up"
        return tr, wav

    def test_windows(self):
        with tempfile.TemporaryDirectory() as td:
            tr, _ = self.trace(Path(td))
            part, full = of.release_windows(tr)
        seg = lambda k: slice(int(tr.seg_i0[k]), int(tr.seg_i0[k] + tr.seg_n[k]))
        self.assertTrue(part[seg(2)].all() and not part[seg(1)].any())          # ladder_b only
        self.assertTrue(part[seg(5)].all() and not part[seg(4)].any())          # step_down's step_b
        self.assertFalse(part[seg(8)].any())                                    # step_up's step_b is a rise
        self.assertTrue(part[seg(11)].all())                                    # random drop ending compressed
        self.assertFalse(part[seg(12)].any() or full[seg(12)].any())            # 2 dB drop: neither
        self.assertTrue(full[seg(14)].all())                                    # random drop to the pilot
        self.assertTrue(full[seg(3)].all())                                     # tail after ladder_b
        self.assertFalse(full[seg(6)].any())                                    # tail after step_b: not a ladder
        self.assertFalse((part & full).any())

    def test_closed_loop_validation_reports_the_figures(self):
        with tempfile.TemporaryDirectory() as td:
            tr, wav = self.trace(Path(td))
            res = of.closed_loop_validation(MODEL, tr, wav)
            wrong = of.closed_loop_validation(dataclasses.replace(MODEL, ratio=2.0), tr, wav)
        n_part = 3000 + 3000 + 500
        n_full = 2000 + 1000
        for r in (res, wrong):
            self.assertAlmostEqual(r["partial_samples"], n_part, delta=0.03 * n_part)
            self.assertAlmostEqual(r["full_samples"], n_full, delta=0.03 * n_full)
            self.assertLess(r["partial_samples"], r["samples"])
        self.assertLess(res["partial_rms_db"], 0.4)
        self.assertLess(res["full_rms_db"], 0.4)
        self.assertGreater(wrong["partial_rms_db"], res["partial_rms_db"] + 0.3)

    def test_a_hold_that_does_not_compress_counts_as_full(self):
        """N1: a ladder_b / step_down step_b below the unit's threshold is a full release, not a partial one."""
        pieces = [(0.5, self.P, "initial_rest", "initial"),
                  (2.0, -20.0, "ladder_a", "ladder"), (3.0, -42.0, "ladder_b", "ladder"), (2.0, self.P, "tail", "ladder"),
                  (2.0, -20.0, "step_a", "step"), (3.0, -42.0, "step_b", "step"), (2.0, self.P, "tail", "step")]
        with tempfile.TemporaryDirectory() as td:
            tr, _, _ = lockin_trace(MODEL, pieces, Path(td))
            tr.seg_cell[4] = tr.seg_cell[5] = tr.seg_cell[6] = "step_down"
            part, full = of.release_windows(tr)
        seg = lambda k: slice(int(tr.seg_i0[k]), int(tr.seg_i0[k] + tr.seg_n[k]))
        self.assertFalse(part.any())
        self.assertTrue(full[seg(2)].all() and full[seg(3)].all() and full[seg(5)].all())

    def test_trace_without_release_windows(self):
        pieces = [(0.5, self.P, "initial_rest", "initial"), (2.0, -20.0, "burst", "matrix"),
                  (2.0, self.P, "tail", "matrix")]
        with tempfile.TemporaryDirectory() as td:
            tr, wav, _ = lockin_trace(MODEL, pieces, Path(td))
            res = of.closed_loop_validation(MODEL, tr, wav)
        self.assertEqual((res["partial_samples"], res["full_samples"]), (0, 0))
        self.assertIsNone(res["partial_rms_db"])
        self.assertIsNone(res["full_rms_db"])
        self.assertIsNotNone(res["rms_db"])


def rec(tid, rms, part=None, n=0, ho=None):
    cl = {"rms_db": rms}
    if part is not None:
        cl.update(partial_rms_db=part, partial_samples=n)
    if ho is not None:
        cl["holdout_rms_db"] = ho
    return {"take": tid, "closed_loop": cl}


def dynp(ff, fb, pff, pfb, samples, ho=(None, None)):
    return {"feedforward": ff, "feedback": fb, "takes": ["t"], "holdout": {"feedforward": ho[0], "feedback": ho[1]},
            "partial": {"feedforward": pff, "feedback": pfb, "samples": samples}}


ST = {"feedforward": 0.8, "feedback": 0.9}


class PooledPartialTests(unittest.TestCase):
    def test_pooling_is_sample_weighted_rms_over_takes_with_both(self):
        by = {"feedforward": {"records": [rec("a", 1.0, 1.0, 1000), rec("b", 1.0, 3.0, 3000), rec("c", 1.0, 9.0, 500)]},
              "feedback": {"records": [rec("a", 1.0, 0.5, 1000), rec("b", 1.0, 1.0, 3000), rec("c", 1.0)]}}
        r = we.topology_dynamic_rmse(by)
        self.assertEqual(r["takes"], ["a", "b", "c"])
        self.assertAlmostEqual(r["partial"]["feedforward"], np.sqrt((1000 * 1.0 + 3000 * 9.0) / 4000))
        self.assertAlmostEqual(r["partial"]["feedback"], np.sqrt((1000 * 0.25 + 3000 * 1.0) / 4000))
        self.assertEqual(r["partial"]["samples"], 4000)

    def test_no_partial_figures(self):
        by = {t: {"records": [rec("a", 1.0)]} for t in ("feedforward", "feedback")}
        r = we.topology_dynamic_rmse(by)
        self.assertEqual(r["partial"], {"feedforward": None, "feedback": None, "samples": 0})


class PartialDecisionTests(unittest.TestCase):
    def test_partial_detects_feedback_when_the_whole_take_ties(self):
        d = we.decide_topology("auto", ST, dynp(0.512, 0.512, 0.40, 0.30, 6000))
        self.assertEqual((d["value"], d["source"], d["evidence"]), ("feedback", "detected", "partial_release"))
        self.assertIn("partial-release", d["reason"])
        self.assertEqual(d["partial_rmse"], {"feedforward": 0.40, "feedback": 0.30, "seconds": 6.0})
        # a whole-take figure a little worse for the winner (within the tolerance) still lets it win
        d = we.decide_topology("auto", ST, dynp(0.500, 0.515, 0.40, 0.30, 6000))
        self.assertEqual((d["value"], d["evidence"]), ("feedback", "partial_release"))
        # and the feed-forward side of the rule
        d = we.decide_topology("auto", ST, dynp(0.512, 0.512, 0.30, 0.40, 6000))
        self.assertEqual((d["value"], d["source"], d["evidence"]), ("feedforward", "detected", "partial_release"))

    def test_winner_worse_on_the_whole_take_by_more_than_the_tolerance(self):
        d = we.decide_topology("auto", ST, dynp(0.500, 0.530, 0.40, 0.30, 6000))
        self.assertEqual((d["value"], d["source"], d["evidence"]), ("feedforward", "ambiguous", None))
        self.assertEqual(d["partial_rmse"]["seconds"], 6.0)            # still reported

    def test_held_out_must_not_favour_the_other_topology(self):
        """N2: the held-out RMSE joins the guard. Unlike the whole take it has no tolerance (2026-12-08:
        fb_opto's partial releases favoured feed-forward by 30 % while held-out favoured feedback by
        0.019 dB, inside the old 0.02 dB tolerance, and feed-forward was detected)."""
        d = we.decide_topology("auto", ST, dynp(0.512, 0.512, 0.40, 0.30, 6000, ho=(0.31, 0.30)))
        self.assertEqual((d["value"], d["evidence"]), ("feedback", "partial_release"))
        self.assertIn("held-out", d["reason"])
        # fb_opto's figures: partial FF 0.166 / FB 0.236, held-out FF 0.139 / FB 0.120 -> ambiguous
        d = we.decide_topology("auto", ST, dynp(0.305, 0.300, 0.166, 0.236, 24750, ho=(0.139, 0.120)))
        self.assertEqual((d["value"], d["source"], d["evidence"]), ("feedforward", "ambiguous", None))
        d = we.decide_topology("auto", ST, dynp(0.512, 0.512, 0.40, 0.30, 6000, ho=(0.30, 0.31)))
        self.assertEqual((d["value"], d["source"], d["evidence"]), ("feedforward", "ambiguous", None))
        d = we.decide_topology("auto", ST, dynp(0.512, 0.512, 0.40, 0.30, 6000, ho=(0.30, 0.35)))
        self.assertEqual((d["value"], d["source"], d["evidence"]), ("feedforward", "ambiguous", None))
        self.assertIn("held-out", d["reason"])

    def test_conflicting_evidence_does_not_fall_through_to_the_whole_take_rule(self):
        """N3: partial favours FF, but FF is worse on the whole take, where FB wins big: ambiguous, not FB."""
        d = we.decide_topology("auto", ST, dynp(1.0, 0.5, 0.30, 0.40, 6000))
        self.assertEqual((d["value"], d["source"], d["evidence"]), ("feedforward", "ambiguous", None))
        for s in ("partial-release", "0.300", "0.400", "whole-take", "1.000", "0.500"):
            self.assertIn(s, d["reason"])
        # same with the roles swapped: partial favours FB, FF wins the whole take big -> ambiguous, FF kept
        d = we.decide_topology("auto", ST, dynp(0.5, 1.0, 0.40, 0.30, 6000))
        self.assertEqual((d["value"], d["source"], d["evidence"]), ("feedforward", "ambiguous", None))
        # a partial margin below the thresholds leaves the whole-take rule in charge
        d = we.decide_topology("auto", ST, dynp(1.0, 0.5, 0.40, 0.38, 6000))
        self.assertEqual((d["value"], d["evidence"]), ("feedback", "whole_take"))

    def test_too_few_partial_seconds_falls_back_to_the_whole_take_rule(self):
        d = we.decide_topology("auto", ST, dynp(0.512, 0.512, 0.40, 0.30, 3900))
        self.assertEqual((d["value"], d["source"], d["evidence"]), ("feedforward", "ambiguous", None))
        d = we.decide_topology("auto", ST, dynp(1.0, 0.5, 0.40, 0.30, 3900))
        self.assertEqual((d["value"], d["source"], d["evidence"]), ("feedback", "detected", "whole_take"))
        d = we.decide_topology("auto", ST, dynp(0.512, 0.512, 0.40, 0.30, 4000))     # exactly 4 s counts
        self.assertEqual(d["evidence"], "partial_release")

    def test_a_small_partial_margin_does_not_decide(self):
        d = we.decide_topology("auto", ST, dynp(0.512, 0.512, 0.40, 0.36, 6000))     # 10 %
        self.assertEqual((d["source"], d["evidence"]), ("ambiguous", None))
        d = we.decide_topology("auto", ST, dynp(0.512, 0.512, 0.100, 0.082, 6000))   # 18 % but 0.018 dB
        self.assertEqual((d["source"], d["evidence"]), ("ambiguous", None))

    def test_declared_is_untouched(self):
        for t in ("feedforward", "feedback"):
            d = we.decide_topology(t, ST, dynp(0.512, 0.512, 0.40, 0.30, 6000))
            self.assertEqual((d["value"], d["source"], d["evidence"]), (t, "declared", None))
            self.assertEqual(d["partial_rmse"]["seconds"], 6.0)

    def test_without_partial_data_nothing_changes(self):
        d = we.decide_topology("auto", ST, {"feedforward": 1.0, "feedback": 0.5, "takes": ["t"]})
        self.assertEqual((d["value"], d["source"], d["evidence"]), ("feedback", "detected", "whole_take"))
        self.assertEqual(d["partial_rmse"], {"feedforward": None, "feedback": None, "seconds": 0.0})
        d = we.decide_topology("auto", ST, None)
        self.assertEqual((d["source"], d["evidence"]), ("ambiguous", None))

    def test_section_shows_the_partial_figures(self):
        d = we.decide_topology("auto", ST, dynp(0.512, 0.512, 0.40, 0.30, 6000))
        html = we.topology_section(d)
        self.assertIn("partial-release GR RMSE (FF / FB)", html)
        self.assertIn("0.400 dB / 0.300 dB over 6.0 s", html)
        self.assertIn("partial-release windows", html)


if __name__ == "__main__":
    unittest.main()
