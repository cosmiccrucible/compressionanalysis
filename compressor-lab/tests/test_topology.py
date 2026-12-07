"""Revision 10: feedback topology - declared, fitted and detected.

* questionnaire `topology` (parse, validate, no effect on the plan),
* `simulate_dynamics` closed loop (every release mode) against the audio-rate model,
* the teacher-forced feedback target of the opto fit (`opto_fit`),
* the decision rule, the take analysis stamp, the report / summary,
* finalize on synthetic projects rendered from the model: FF single, FB single, FF opto, FB opto
  (declared fits; auto never picks the wrong topology; feed-forward projects are unchanged).

unittest, numpy only. The synthetic projects are built in a temporary folder; the numbers of the
finalize cases are printed (they go to scratch\\rev10 when COMPLENS_REV10_OUT is set).
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from complens import opto_fit as of  # noqa: E402
from complens import wizard_engine as we  # noqa: E402
from complens.analysis import model_for_topology  # noqa: E402
from complens.audio import read_wav  # noqa: E402
from complens.fit_dynamics import simulate_dynamics  # noqa: E402
from complens.model import (CompressorParams, UniversalCompressor, behaviour_params,  # noqa: E402
                            load_params, sine_detector_offset_db)
from test_finalize_behaviours import (UNIT, render_through, run_cli, short_dynamics_config,  # noqa: E402
                                      write_take)
from test_opto import SR, make_trace, opto_params, sine_program  # noqa: E402
from test_wizard_engine import la2a_questionnaire, make_plan, quick_main_probe  # noqa: E402

OUT = Path(os.environ["COMPLENS_REV10_OUT"]) if os.environ.get("COMPLENS_REV10_OUT") else None


def fb(p: CompressorParams) -> CompressorParams:
    return dataclasses.replace(p, topology="feedback")


# ---------------------------------------------------------------------------
# questionnaire
# ---------------------------------------------------------------------------

class QuestionnaireTests(unittest.TestCase):
    def test_default_and_values(self):
        self.assertEqual(we.normalize_questionnaire(la2a_questionnaire())["topology"], "auto")
        for v in ("auto", "feedforward", "feedback"):
            self.assertEqual(we.normalize_questionnaire(la2a_questionnaire(topology=v))["topology"], v)
        self.assertEqual(we.normalize_questionnaire(la2a_questionnaire(topology=" Feedback "))["topology"], "feedback")
        self.assertEqual(we.normalize_questionnaire(la2a_questionnaire(topology=None))["topology"], "auto")

    def test_invalid_values_are_refused(self):
        for v in ("fb", "", 1, True, ["feedback"]):
            with self.assertRaises(we.WizardError, msg=repr(v)):
                we.normalize_questionnaire(la2a_questionnaire(topology=v))

    def test_plan_and_signature_do_not_depend_on_it(self):
        base = json.dumps(make_plan(la2a_questionnaire()), sort_keys=True)
        for v in ("auto", "feedforward", "feedback"):
            self.assertEqual(json.dumps(make_plan(la2a_questionnaire(topology=v)), sort_keys=True), base, v)

    def test_project_topology_reads_project_json(self):
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            self.assertEqual(we._project_topology(proj), "auto")                      # no project.json
            (proj / "project.json").write_text(json.dumps({"questionnaire": {}}), encoding="utf-8")
            self.assertEqual(we._project_topology(proj), "auto")                      # old project
            (proj / "project.json").write_text(
                json.dumps({"questionnaire": {"topology": "feedback"}}), encoding="utf-8")
            self.assertEqual(we._project_topology(proj), "feedback")
            (proj / "project.json").write_text(
                json.dumps({"questionnaire": {"topology": "sideways"}}), encoding="utf-8")
            with self.assertRaises(we.WizardError):
                we._project_topology(proj)


# ---------------------------------------------------------------------------
# simulate_dynamics: the closed loop
# ---------------------------------------------------------------------------

def audio_vs_control(p: CompressorParams, pieces, tol_edge: int = 8) -> tuple[float, float]:
    """(RMS dB, max GR) of the 1 kHz control-rate simulation against the audio-rate model."""
    from complens.dynamics import lockin_amp, lockin_window
    x = sine_program(pieces)
    _, gr = UniversalCompressor(p, SR, 1).process(x[:, None], record_gr=True)
    ga = gr[::48, 0]
    w = lockin_window(1000.0, SR)
    level = 20.0 * np.log10(np.maximum(lockin_amp(x, 0, 1000.0, SR, w)[::48], 1e-9))
    off = sine_detector_offset_db(p, SR)
    gc = simulate_dynamics(level.tolist(), p, 1000.0, level_offset_db=off)
    mask = np.ones(level.size, dtype=bool)
    edge = 0.0
    for dur, _ in pieces[:-1]:
        edge += dur
        c = int(round(edge * 1000))
        mask[max(0, c - tol_edge):c + tol_edge + 1] = False
    mask[:tol_edge] = False
    e = (gc - ga[:gc.size])[mask]
    return float(np.sqrt(np.mean(e * e))), float(ga.max())


PIECES = [(0.5, -45.0), (2.0, -18.0), (1.5, -45.0), (0.2, -24.0), (1.0, -45.0), (0.6, -30.0),
          (0.4, -20.0), (2.0, -45.0)]


class ClosedLoopTests(unittest.TestCase):
    def test_feedforward_is_unchanged(self):
        """The same call with the topology left at its default (and sidechain_source input) is bit-identical."""
        p = opto_params(3, dose=2.0)
        lv = [-30.0 + 12.0 * math.sin(i / 90.0) for i in range(3000)]
        a = simulate_dynamics(lv, p, 1000.0, level_offset_db=-0.2)
        b = simulate_dynamics(lv, dataclasses.replace(p, topology="feedforward", sidechain_source="input"),
                              1000.0, level_offset_db=-0.2)
        self.assertTrue(np.array_equal(a, b))

    def test_feedback_differs_and_is_closed_loop(self):
        p = opto_params(3, dose=2.0)
        lv = [-45.0] * 200 + [-18.0] * 1500 + [-45.0] * 300
        ff = simulate_dynamics(lv, p, 1000.0)
        fbk = simulate_dynamics(lv, fb(p), 1000.0)
        self.assertLess(float(fbk.max()), float(ff.max()) - 1.0)    # the loop reads the reduced signal
        # one step of delay: the first step of a burst sees the full level
        self.assertAlmostEqual(float(fbk[200]), float(simulate_dynamics(lv, p, 1000.0)[200]), places=9)

    def test_sidechain_source_output_is_feedback_too(self):
        p = opto_params(2)
        lv = [-45.0] * 100 + [-18.0] * 800
        a = simulate_dynamics(lv, fb(p), 1000.0)
        b = simulate_dynamics(lv, dataclasses.replace(p, sidechain_source="output"), 1000.0)
        self.assertTrue(np.array_equal(a, b))

    def test_agrees_with_the_audio_rate_model_for_every_release_mode(self):
        base = dict(threshold_db=-30.0, ratio=4.0, knee_db=4.0, attack_ms=10.0, topology="feedback")
        cases = {
            "single": CompressorParams(**base, release_ms=150.0),
            "single+linear": CompressorParams(**base, release_ms=80.0, release_lin_db_s=40.0),
            "dual": CompressorParams(**base, release_mode="dual", release_fast_ms=60.0, release_slow_ms=900.0,
                                     release_fast_fraction=0.6),
            "auto": CompressorParams(**base, release_mode="auto", release_fast_ms=60.0, release_slow_ms=900.0,
                                     release_memory_ms=2000.0, release_auto_depth=0.8),
            "opto": dataclasses.replace(opto_params(3, dose=2.0), topology="feedback"),
        }
        for name, p in cases.items():
            rms, peak = audio_vs_control(p, PIECES)
            print(f"closed loop {name}: control-rate vs audio-rate RMS {rms:.4f} dB (GR peak {peak:.1f} dB)")
            self.assertGreater(peak, 3.0, name)
            self.assertLess(rms, 0.25, f"{name}: {rms:.4f} dB")

    def test_rms_detector_in_the_loop(self):
        p = CompressorParams(threshold_db=-30.0, ratio=4.0, knee_db=4.0, attack_ms=10.0, release_ms=150.0,
                             topology="feedback", detector="rms", rms_window_ms=10.0)
        lv = [-45.0] * 100 + [-18.0] * 800
        ff = simulate_dynamics(lv, dataclasses.replace(p, topology="feedforward"), 1000.0)
        fbk = simulate_dynamics(lv, p, 1000.0)
        self.assertLess(float(fbk.max()), float(ff.max()))


# ---------------------------------------------------------------------------
# teacher forcing
# ---------------------------------------------------------------------------

class TeacherForcingTests(unittest.TestCase):
    def test_cell_signal_is_recovered_from_the_recorded_output(self):
        """y -> gain-cell output: the signal model.py feeds back (x * 10 ** (-ge / 20)), also with makeup,
        output gain and auto makeup."""
        p = CompressorParams(threshold_db=-30.0, ratio=4.0, knee_db=4.0, attack_ms=5.0, release_ms=100.0,
                             topology="feedback", makeup_db=3.0, output_gain_db=1.5, auto_makeup=0.4)
        x = sine_program([(0.3, -45.0), (1.0, -18.0), (0.5, -45.0)])
        y, gr_cell = UniversalCompressor(p, SR, 1).process(x[:, None], record_gr=True)
        ge = gr_cell[:, 0]
        gr_raw = ge * (1.0 - p.auto_makeup)               # the gain change the lock-in measures
        cell = of.feedback_cell_signal(p, y[:, 0], gr_raw)
        want = x * 10.0 ** (-ge * 0.05)
        err = float(np.max(np.abs(cell - want)))
        self.assertLess(err, 1e-6 * float(np.max(np.abs(want))) + 1e-9, err)

    def test_target_series_reads_the_cell_signal(self):
        p = fb(CompressorParams(threshold_db=-30.0, ratio=4.0, knee_db=4.0, attack_ms=5.0, release_ms=100.0))
        x = sine_program([(1.0, -18.0)])
        t_in = of.segment_target(p, x, SR)                 # GR 0 read (the probe)
        t_cell = of.segment_target(p, x * 10.0 ** (-10.0 * 0.05), SR, cell=True)
        self.assertGreater(t_in, t_cell + 1.0)
        with self.assertRaises(ValueError):                # the rms detector stays unsupported
            of.target_series(dataclasses.replace(p, detector="rms"), x, SR)

    def test_signature_includes_the_topology(self):
        p = opto_params(3)
        self.assertNotEqual(of._static_signature(p), of._static_signature(fb(p)))
        self.assertNotEqual(of._static_signature(fb(p)),
                            of._static_signature(dataclasses.replace(p, sidechain_source="input", topology="feedback",
                                                                     name="x")))
        # the feed-forward signature is the old recipe
        import zlib
        self.assertEqual(of._static_signature(p), zlib.crc32(json.dumps(p.to_dict(), sort_keys=True).encode()))

    def test_sim_targets_follow_the_measured_gr(self):
        """A feedback unit rendered at steady levels: the teacher-forced target of every long segment is its
        steady GR (single release: target = GR at rest of the loop); feed-forward is untouched."""
        p = CompressorParams(threshold_db=-30.0, ratio=4.0, knee_db=4.0, attack_ms=3.0, release_ms=60.0,
                             topology="feedback")
        pieces = [(0.5, -45.0, "initial_rest", "initial"), (2.0, -20.0, "burst", "matrix"),
                  (1.0, -45.0, "tail", "matrix"), (2.0, -26.0, "burst", "matrix"), (1.0, -45.0, "tail", "matrix")]
        tr = make_trace([(d, l, k, g) for d, l, k, g in pieces])
        x = sine_program([(d, l) for d, l, _, _ in pieces])
        _, gr = UniversalCompressor(p, SR, 1).process(x[:, None], record_gr=True)
        tr.gr = gr[::48, 0][:tr.n].copy()
        off = sine_detector_offset_db(p, SR)
        sim = of.Sim(tr, p, off)
        for k in (1, 3):
            steady = float(np.mean(tr.gr[tr.seg_i0[k] + int(0.8 * tr.seg_n[k]):tr.seg_i0[k] + tr.seg_n[k]]))
            self.assertGreater(steady, 2.0)
            self.assertAlmostEqual(float(sim.u[k]), steady, delta=0.15, msg=f"segment {k}")
        self.assertEqual(float(sim.u[0]), 0.0)
        # without teacher forcing the same segments would be read as feed-forward targets
        sim_ff = of.Sim(tr, dataclasses.replace(p, topology="feedforward"), off)
        self.assertGreater(float(sim_ff.u[1]), float(sim.u[1]) + 1.0)


# ---------------------------------------------------------------------------
# units of the closed-loop score; closed-loop refinement of the teacher-forced fit
# ---------------------------------------------------------------------------

def lockin_trace(p: CompressorParams, pieces, tmp: Path):
    """(Trace with the lock-in GR of ``p``'s own output, probe wav, cell GR per grid step).

    The trace GR is what the capture analysis measures (gain change = cell GR x (1 - auto_makeup)); the
    cell GR is the model's ``record_gr``."""
    from complens.audio import write_wav
    from complens.dynamics import lockin_amp, lockin_window
    tr = make_trace([(d, l, k, g) for d, l, k, g in pieces])
    x = sine_program([(d, l) for d, l, _, _ in pieces])
    y, ge = UniversalCompressor(p, SR, 1).process(x[:, None], record_gr=True)
    w = lockin_window(1000.0, SR)
    ai = lockin_amp(x, 0, 1000.0, SR, w)[::48][:tr.n]
    ao = lockin_amp(y[:, 0], 0, 1000.0, SR, w)[::48][:tr.n]
    tr.gr = -20.0 * np.log10(np.maximum(ao, 1e-12) / np.maximum(ai, 1e-12))     # rested gain is 0 dB
    wav = tmp / "probe.wav"
    write_wav(wav, x, SR)
    return tr, wav, ge[::48, 0][:tr.n]


UNIT_PIECES = [(0.5, -45.0, "initial_rest", "initial"), (2.0, -20.0, "burst", "matrix"),
               (1.5, -45.0, "tail", "matrix"), (2.0, -26.0, "burst", "matrix"), (1.5, -45.0, "tail", "matrix")]


class ClosedLoopUnitsTests(unittest.TestCase):
    """The model's GR is the gain-cell GR, the lock-in GR the gain change cell x (1 - auto_makeup); the closed-loop
    score compares them in one unit (measured gain-change dB) whatever the auto makeup."""

    def check_topology(self, topology: str):
        p = CompressorParams(threshold_db=-30.0, ratio=4.0, knee_db=4.0, attack_ms=3.0, release_ms=60.0,
                             auto_makeup=0.5, topology=topology)
        with tempfile.TemporaryDirectory() as td:
            tr, wav, ge = lockin_trace(p, UNIT_PIECES, Path(td))
            hold = int(0.8 * tr.seg_n[1])
            steady = float(np.mean(tr.gr[tr.seg_i0[1] + hold:tr.seg_i0[1] + tr.seg_n[1]]))
            steady_cell = float(np.mean(ge[tr.seg_i0[1] + hold:tr.seg_i0[1] + tr.seg_n[1]]))
            self.assertGreater(steady_cell, 4.0)
            self.assertAlmostEqual(steady, steady_cell * 0.5, delta=0.25)       # measured = cell x (1 - auto)
            cell = of.to_cell_units(tr, p)
            self.assertAlmostEqual(float(cell.gr_unit), 0.5)
            self.assertAlmostEqual(float(np.mean(cell.gr[tr.seg_i0[1] + hold:tr.seg_i0[1] + tr.seg_n[1]])),
                                   steady_cell, delta=0.5)
            self.assertIs(of.to_cell_units(cell, p), cell)                         # idempotent
            # recorded GR (cell units x the factor) and the lock-in reconstruction score the same
            rec = copy.copy(tr)
            rec.gr = ge * 0.5
            a = of.closed_loop_validation(p, tr, wav)
            b = of.closed_loop_validation(p, rec, wav)
            self.assertLess(b["rms_db"], 0.1)
            self.assertLess(a["rms_db"], 0.35, a)
            self.assertAlmostEqual(a["rms_db"], b["rms_db"], delta=0.3)
            # a wrong model is scored in measured gain-change dB: half of its cell-unit error
            wrong = dataclasses.replace(p, ratio=2.0)
            c = of.closed_loop_validation(wrong, tr, wav)
            _, ge2 = UniversalCompressor(wrong, SR, 1).process(sine_program([(d, l) for d, l, _, _ in UNIT_PIECES])[:, None],
                                                              record_gr=True)
            m = np.zeros(tr.n, dtype=bool)
            m[tr.train_idx] = True
            m &= np.isfinite(tr.gr) & (tr.level_db > of.SILENCE_DB + 1)
            expect = float(np.sqrt(np.mean(((ge2[::48, 0][:tr.n] - ge) * 0.5)[m] ** 2)))
            self.assertAlmostEqual(c["rms_db"], expect, delta=0.35 * expect + 0.1)
            self.assertGreater(c["rms_db"], 0.3)

    def test_feedforward_auto_makeup(self):
        self.check_topology("feedforward")

    def test_feedback_auto_makeup(self):
        self.check_topology("feedback")

    def test_no_auto_makeup_is_unchanged(self):
        p = CompressorParams(threshold_db=-30.0, ratio=4.0, knee_db=4.0, attack_ms=3.0, release_ms=60.0)
        tr = make_trace(UNIT_PIECES)
        self.assertIs(of.to_cell_units(tr, p), tr)
        self.assertEqual(of.cell_gr_unit(p), 1.0)
        self.assertEqual(of.cell_gr_unit(dataclasses.replace(p, auto_makeup=0.9)), 1.0)    # unidentifiable

    def test_teacher_forced_targets_follow_the_cell_gr(self):
        """A feedback unit with auto makeup: the teacher-forced target of a steady segment is its steady cell
        GR (not the gain change)."""
        p = CompressorParams(threshold_db=-30.0, ratio=4.0, knee_db=4.0, attack_ms=3.0, release_ms=60.0,
                             auto_makeup=0.5, topology="feedback")
        with tempfile.TemporaryDirectory() as td:
            tr, _, ge = lockin_trace(p, UNIT_PIECES, Path(td))
        sim = of.Sim(tr, p, sine_detector_offset_db(p, SR))
        steady = float(np.mean(ge[tr.seg_i0[1] + int(0.8 * tr.seg_n[1]):tr.seg_i0[1] + tr.seg_n[1]]))
        self.assertAlmostEqual(float(sim.u[1]), steady, delta=0.5)


class RefinementTests(unittest.TestCase):
    """Teacher forcing biases the fitted time constants of a feedback unit; the free-running refinement removes it."""

    PIECES = [(0.2, -60.0, "initial_rest", "initial")] + [
        x for lv in (-10.0, -16.0, -10.0, -22.0) for x in ((0.8, lv, "burst", "matrix"), (3.0, -60.0, "tail", "matrix"))]

    def case(self, ratio, curve):
        tr = make_trace(self.PIECES)
        base = dict(threshold_db=-30.0, ratio=ratio, knee_db=0.0, attack_ms=20.0, release_ms=300.0,
                    topology="feedback")
        if curve:
            base.update(curve=curve, ratio_ref=ratio, knee_ref=0.0)
        truth = CompressorParams(**base)
        lv = tr.level_db.tolist()
        g = simulate_dynamics(lv, truth, 1000.0)
        tr.gr = g.copy()
        of._finish_masks(tr)
        v = of.make_variant("single")
        prob = of.Problem([tr], [of.Sim(tr, truth, 0.0)], weighting="rmse")
        x, _, _ = of.optimise(v, prob, np.random.default_rng(1), n_rand=200, n_starts=2, nm_iter=150)
        d0 = of.unpack(v, x)
        r = of.closed_loop_refine(v, x, tr, truth, 0.0, 30.0)
        d1 = of.unpack(v, r["x"])

        def cl(d):
            return float(np.sqrt(np.mean((simulate_dynamics(lv, of.to_params(v, d, truth), 1000.0) - g) ** 2)))
        return d0, d1, cl(d0), cl(d1), r

    def test_bias_is_removed(self):
        for ratio, curve in ((4.0, None), (1e6, None), (4.0, [[-10, 0], [0, 0], [10, 30], [40, 120]])):
            d0, d1, e0, e1, r = self.case(ratio, curve)
            tag = f"ratio {ratio:g} curve {bool(curve)}"
            print(f"\n[refine {tag}] teacher-forced attack {d0['attack_ms']:.2f} ms (true 20), closed-loop RMSE "
                  f"{e0:.3f} dB -> refined attack {d1['attack_ms']:.2f} ms, {e1:.3f} dB ({r['evals']} evals)")
            self.assertLess(d0["attack_ms"], 12.0, tag)             # the bias exists (tau / (1 + k))
            self.assertTrue(r["applied"], tag)
            self.assertAlmostEqual(d1["attack_ms"], 20.0, delta=2.0, msg=tag)
            self.assertLess(e1, 0.5 * e0, tag)
            self.assertLessEqual(r["after"], r["before"])

    def test_never_worse_and_zero_budget_keeps_the_fit(self):
        tr = make_trace(self.PIECES)
        truth = CompressorParams(threshold_db=-30.0, ratio=4.0, knee_db=0.0, attack_ms=20.0, release_ms=300.0,
                                 topology="feedback")
        tr.gr = simulate_dynamics(tr.level_db.tolist(), truth, 1000.0)
        of._finish_masks(tr)
        v = of.make_variant("single")
        x = np.log([20.0, 300.0])                       # already the truth: nothing to gain
        r = of.closed_loop_refine(v, x, tr, truth, 0.0, 5.0)
        self.assertLessEqual(r["after"], r["before"] + 1e-12)
        np.testing.assert_allclose(of.unpack(v, r["x"])["attack_ms"], 20.0, rtol=0.02)
        r0 = of.closed_loop_refine(v, x, tr, truth, 0.0, 0.0)
        self.assertFalse(r0["applied"])
        np.testing.assert_array_equal(r0["x"], x)

    def test_snippets_start_at_rest_and_skip_the_holdout(self):
        tr = make_trace(self.PIECES + [(1.0, -20.0, "burst", "random"), (3.0, -60.0, "tail", "random")])
        sn = of.refine_snippets(tr)
        self.assertEqual(len(sn), 4)
        for a, b in sn:
            self.assertLess(a, b)
            self.assertLessEqual(b, tr.n)



# ---------------------------------------------------------------------------
# the decision rule and the report
# ---------------------------------------------------------------------------

def dyn(ff, fb_, ho=None):
    d = {"feedforward": ff, "feedback": fb_, "takes": ["dyn_opto"]}
    if ho is not None:
        d["holdout"] = {"feedforward": ho[0], "feedback": ho[1]}
    return d


class DecisionTests(unittest.TestCase):
    ST = {"feedforward": 0.8, "feedback": 0.9}

    def test_declared(self):
        for t in ("feedforward", "feedback"):
            d = we.decide_topology(t, self.ST, None)
            self.assertEqual((d["value"], d["source"]), (t, "declared"))
        d = we.decide_topology("feedback", self.ST, dyn(1.0, 2.0))      # the numbers are reported, not obeyed
        self.assertEqual((d["value"], d["source"]), ("feedback", "declared"))
        self.assertEqual(d["margin"]["winner"], "feedforward")

    def test_auto_detects_feedback_and_feedforward(self):
        d = we.decide_topology("auto", self.ST, dyn(1.00, 0.50))
        self.assertEqual((d["value"], d["source"]), ("feedback", "detected"))
        self.assertAlmostEqual(d["margin"]["db"], 0.5)
        self.assertAlmostEqual(d["margin"]["relative"], 0.5)
        d = we.decide_topology("auto", self.ST, dyn(0.5, 1.0))
        self.assertEqual((d["value"], d["source"]), ("feedforward", "detected"))

    def test_both_conditions_are_needed(self):
        # 20 % lower but only 0.016 dB: ambiguous (floor 0.02 dB)
        d = we.decide_topology("auto", self.ST, dyn(0.080, 0.064))
        self.assertEqual((d["value"], d["source"]), ("feedforward", "ambiguous"))
        # 20 % and 0.04 dB lower: detected (the 0.1 dB floor would have refused it)
        d = we.decide_topology("auto", self.ST, dyn(0.20, 0.16))
        self.assertEqual((d["value"], d["source"]), ("feedback", "detected"))
        # 0.5 dB lower but only 10 %: ambiguous
        d = we.decide_topology("auto", self.ST, dyn(5.0, 4.5))
        self.assertEqual((d["value"], d["source"]), ("feedforward", "ambiguous"))
        # exactly at the relative limit (15 %) the rule holds
        d = we.decide_topology("auto", self.ST, dyn(0.8, 0.8 * 0.85 - 1e-9))
        self.assertEqual(d["source"], "detected")
        self.assertIn("declare", d["reason"] if d["source"] == "ambiguous" else "declare")

    def test_held_out_must_agree(self):
        # the train margin favours feedback, the held-out one does not: ambiguous
        d = we.decide_topology("auto", self.ST, dyn(1.0, 0.5, ho=(0.30, 0.35)))
        self.assertEqual((d["value"], d["source"]), ("feedforward", "ambiguous"))
        self.assertIn("held-out", d["reason"])
        self.assertIn("declare", d["reason"])
        # held-out agrees: detected, and the reason quotes it
        d = we.decide_topology("auto", self.ST, dyn(1.0, 0.5, ho=(0.35, 0.30)))
        self.assertEqual((d["value"], d["source"]), ("feedback", "detected"))
        self.assertIn("held-out", d["reason"])
        self.assertEqual(d["holdout_rmse"], {"feedforward": 0.35, "feedback": 0.30})
        # the reverse for feed-forward
        d = we.decide_topology("auto", self.ST, dyn(0.5, 1.0, ho=(0.40, 0.30)))
        self.assertEqual((d["value"], d["source"]), ("feedforward", "ambiguous"))
        # no held-out figure: the train rule alone decides
        d = we.decide_topology("auto", self.ST, dyn(0.5, 1.0))
        self.assertEqual((d["value"], d["source"]), ("feedforward", "detected"))

    def test_ambiguous_keeps_feedforward_and_suggests_declaring(self):
        d = we.decide_topology("auto", self.ST, dyn(1.0, 0.95))
        self.assertEqual((d["value"], d["source"]), ("feedforward", "ambiguous"))
        self.assertIn("declare", d["reason"])
        self.assertIn("Ambiguous", we.topology_section(d))

    def test_ambiguous_with_a_static_preference_for_feedback_says_so(self):
        """QC N5: auto keeps feed-forward but the static fit preferred feedback: the reason and the block say so."""
        for dd in (dyn(1.0, 0.95), None):
            d = we.decide_topology("auto", self.ST, dd, "feedback")
            self.assertEqual((d["value"], d["source"]), ("feedforward", "ambiguous"))
            self.assertEqual(d["static_preferred"], "feedback")
            self.assertIn("static fit preferred feedback", d["reason"])
            self.assertIn("declare feedback", d["reason"])
            self.assertIn("static fit preferred feedback", we.topology_section(d))
        d = we.decide_topology("auto", self.ST, dyn(1.0, 0.95), "feedforward")
        self.assertNotIn("preferred", d["reason"])
        d = we.decide_topology("feedforward", self.ST, dyn(1.0, 0.95), "feedback")      # declared: no note
        self.assertNotIn("preferred", d["reason"])
        d = we.decide_topology("auto", self.ST, dyn(1.0, 0.4), "feedback")              # detected: no note
        self.assertEqual(d["source"], "detected")
        self.assertNotIn("preferred", d["reason"])

    def test_no_dynamic_data_is_ambiguous_feedforward(self):
        for dd in (None, dyn(None, None), dyn(1.0, None)):
            d = we.decide_topology("auto", self.ST, dd)
            self.assertEqual((d["value"], d["source"]), ("feedforward", "ambiguous"))
            self.assertIn("no dynamic fit", d["reason"])

    def test_dynamic_rmse_averages_takes_with_both_topologies(self):
        def rec(tid, v, err=None):
            r = {"take": tid, "closed_loop": {"rms_db": v}}
            if err:
                r["error"] = err
            return r
        by = {"feedforward": {"records": [rec("a", 1.0), rec("b", 3.0), rec("c", 9.0)]},
              "feedback": {"records": [rec("a", 0.5), rec("b", 1.5, err="boom"), rec("c", 2.0)]}}
        r = we.topology_dynamic_rmse(by)
        self.assertEqual(r["takes"], ["a", "c"])
        self.assertAlmostEqual(r["feedforward"], 5.0)
        self.assertAlmostEqual(r["feedback"], 1.25)
        self.assertEqual(r["holdout"], {"feedforward": None, "feedback": None})     # no held-out figures
        for t, vals in (("feedforward", (0.4, 0.8)), ("feedback", (0.2, 0.6))):
            by[t]["records"][0]["closed_loop"]["holdout_rms_db"] = vals[0]
            by[t]["records"][2]["closed_loop"]["holdout_rms_db"] = vals[1]
        r = we.topology_dynamic_rmse(by)
        self.assertAlmostEqual(r["holdout"]["feedforward"], 0.6)
        self.assertAlmostEqual(r["holdout"]["feedback"], 0.4)

    def test_section_html(self):
        d = we.decide_topology("auto", self.ST, dyn(1.0, 0.5))
        html = we.topology_section(d)
        self.assertTrue(html.startswith("<h2>Topology</h2>"))
        self.assertIn("feedback", html)
        self.assertIn("detected", html)
        self.assertIn("0.800 dB / 0.900 dB", html)
        self.assertNotIn("Ambiguous", html)


# ---------------------------------------------------------------------------
# the take analysis stamp
# ---------------------------------------------------------------------------

class AnalysisStampTests(unittest.TestCase):
    def make(self, probe: str, stamp, extra=None):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        proj = Path(td.name)
        d = write_take(proj, "t1", "t1", probe)
        (d / "recorded.wav").write_bytes(b"x")
        a = d / "analysis"
        a.mkdir()
        s = {"version": 1, "ok": True, "probe": probe}
        if stamp is not None:
            s["analysis_version"] = stamp
        s.update(extra or {})
        (a / "take_summary.json").write_text(json.dumps(s), encoding="utf-8")
        time.sleep(0.02)
        os.utime(d / "recorded.wav", (time.time() - 100, time.time() - 100))     # the summary is newer
        return proj, d

    def needs(self, proj, d):
        return we._needs_analysis(proj, d, json.loads((d / "take.json").read_text()))

    def test_missing_or_old_stamp_is_reanalysed_current_is_not(self):
        for probe in ("main", "main_long", "dynamics"):
            proj, d = self.make(probe, None)
            self.assertTrue(self.needs(proj, d), probe + " no stamp")
            proj, d = self.make(probe, we.ANALYSIS_VERSION - 1)
            self.assertTrue(self.needs(proj, d), probe + " old stamp")
            proj, d = self.make(probe, we.ANALYSIS_VERSION)
            self.assertFalse(self.needs(proj, d), probe + " current stamp")

    def test_other_probe_kinds_are_not_touched(self):
        proj, d = self.make("attack", None)
        self.assertFalse(self.needs(proj, d))

    def test_version_was_bumped(self):
        self.assertGreaterEqual(we.ANALYSIS_VERSION, 2)

    def test_a_changed_declaration_reanalyses_the_main_take(self):
        proj, d = self.make("main", we.ANALYSIS_VERSION, {"topology_declared": "auto"})
        self.assertFalse(self.needs(proj, d))
        (proj / "project.json").write_text(json.dumps({"questionnaire": {"topology": "feedback"}}), encoding="utf-8")
        self.assertTrue(self.needs(proj, d))
        proj2, d2 = self.make("main", we.ANALYSIS_VERSION, {"topology_declared": "feedback"})
        (proj2 / "project.json").write_text(json.dumps({"questionnaire": {"topology": "feedback"}}), encoding="utf-8")
        self.assertFalse(self.needs(proj2, d2))

    def test_analyze_take_writes_the_stamp_and_both_models(self):
        from test_wizard_engine import SR as WSR  # noqa: F401
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wav, man = quick_main_probe(root / "lib" / "main")
            proj = root / "p"
            d = write_take(proj, "01_ref", "ref", "main", probe_wav=str(wav), probe_manifest=str(man),
                           reference=True, library_version=1,
                           settings={"release_behaviour": "fixed", "release_s": 0.12, "attack_ms": 3,
                                     "ratio": 4, "compressor": "in"})
            truth = fb(CompressorParams(**UNIT, release_mode="single"))
            render_through(truth, wav, d / "recorded.wav")
            rc, text, _ = run_cli("analyze-take", "--project", str(proj), "--take", str(d), "--no-validate")
            self.assertEqual(rc, 0, text)
            s = json.loads((d / "analysis" / "take_summary.json").read_text())
            self.assertEqual(s["analysis_version"], we.ANALYSIS_VERSION)
            self.assertEqual(s["topology_declared"], "auto")
            res = json.loads((d / "analysis" / "analysis.json").read_text())
            for t in ("feedforward", "feedback"):
                m = model_for_topology(res, t)
                self.assertIsNotNone(m, t)
                self.assertEqual(m.topology, t)
                self.assertIn("gain_reduction_db", res["static"]["by_topology"][t])
                self.assertIn("local_ratio", res["static"]["by_topology"][t])
            # a declaration forces the static fit of the take model
            (proj / "project.json").write_text(json.dumps({"questionnaire": {"topology": "feedforward"}}),
                                               encoding="utf-8")
            rc, text, _ = run_cli("analyze-take", "--project", str(proj), "--take", str(d), "--no-validate")
            res2 = json.loads((d / "analysis" / "analysis.json").read_text())
            self.assertEqual(res2["model"]["topology"], "feedforward")
            self.assertTrue(res2["static"]["topology_forced"])
            self.assertEqual(res2["model_by_topology"]["feedback"]["topology"], "feedback")


# ---------------------------------------------------------------------------
# finalize on synthetic projects rendered from the model
# ---------------------------------------------------------------------------

OPTO_TRUTH = dict(release_mode="opto", opto_weights=[0.75, 0.2, 0.05], opto_charge_ms=[3.0, 150.0, 3000.0],
                  opto_release_ms=[40.0, 900.0, 5000.0], opto_dose_k=4.0)
CASES = {
    "ff_single": (CompressorParams(**UNIT, release_mode="single"), "fixed"),
    "fb_single": (fb(CompressorParams(**UNIT, release_mode="single")), "fixed"),
    "ff_opto": (CompressorParams(**UNIT, **OPTO_TRUTH), "opto"),
    "fb_opto": (fb(CompressorParams(**UNIT, **OPTO_TRUTH)), "opto"),
    # 0.6: inside a feedback loop auto makeup trades against the ratio; at 0.4 the static curve (probe up to
    # -4 dB RMS since library version 4) is fitted as ratio 1.5 with no auto makeup, and only the clipped
    # top steps of the earlier probe let the feed-forward fit see it.
    "fb_auto_makeup": (fb(CompressorParams(**UNIT, auto_makeup=0.6, release_mode="single")), "fixed"),
}


class FinalizeTopologyTests(unittest.TestCase):
    """finalize on projects whose takes were rendered through a known model (quick budget)."""

    @classmethod
    def setUpClass(cls):
        from complens.dynamics_probe import write_dynamics_probe
        cls.td = tempfile.TemporaryDirectory()
        cls.root = Path(cls.td.name)
        cls.main_wav, cls.main_json = quick_main_probe(cls.root / "lib" / "main")
        cfg = short_dynamics_config()
        cls.dyn_wav, cls.dyn_json, _ = write_dynamics_probe(cls.root / "lib" / "dyn", cfg, CompressorParams(**UNIT),
                                                           markers=True)
        cls.results: dict = {}

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def project(self, name: str, truth: CompressorParams, behaviour: str, topology) -> Path:
        proj = self.root / name
        proj.mkdir()
        q = {"unit": {"name": name}, "release": {"opto": behaviour == "opto", "auto": False,
                                                    "fixed_positions_s": [0.12] if behaviour == "fixed" else []}}
        if topology is not None:
            q["topology"] = topology
        (proj / "project.json").write_text(json.dumps({"version": 1, "name": name, "questionnaire": q}),
                                           encoding="utf-8")
        d = write_take(proj, "01_ref", "ref", "main", probe_wav=str(self.main_wav),
                       probe_manifest=str(self.main_json), reference=True, library_version=1,
                       settings={"release_behaviour": behaviour, "release_s": 0.12, "attack_ms": 3,
                                 "ratio": 4, "compressor": "in"})
        render_through(truth, self.main_wav, d / "recorded.wav")
        tid = "dyn_opto" if behaviour == "opto" else "dyn_r0.12"
        d2 = write_take(proj, "02_" + tid, tid, "dynamics", probe_wav=str(self.dyn_wav),
                        probe_manifest=str(self.dyn_json), reference=False, library_version=1,
                        settings={"release_behaviour": behaviour, "release_s": 0.12, "compressor": "in"})
        render_through(truth, self.dyn_wav, d2 / "recorded.wav")
        return proj

    def run_finalize(self, proj: Path) -> dict:
        t0 = time.time()
        rc, text, res = run_cli("finalize", "--project", str(proj), "--no-validate", "--fit-budget", "4")
        self.assertEqual(rc, 0, text)
        summ = json.loads((proj / "deliverables" / "summary.json").read_text())
        summ["_seconds"] = time.time() - t0
        summ["_text"] = text
        return summ

    def closed_loop_gr_rmse(self, proj: Path, truth: CompressorParams) -> float:
        """Gain-change RMSE (dB, 1 ms grid) of the delivered model against the truth on the dynamics probe.
        record_gr is the gain-cell GR; the gain change the capture measures is ge * (1 - auto_makeup), so each
        model is converted with its own auto makeup before they are compared (Revision 10 QC 2)."""
        x, sr = read_wav(self.dyn_wav)
        x = x[:, :1].astype(np.float64)
        _, g_true = UniversalCompressor(truth, sr, 1).process(x, record_gr=True)
        m = behaviour_params(load_params(proj / "deliverables" / "model.json"))
        _, g_fit = UniversalCompressor(m, sr, 1).process(x, record_gr=True)
        step = sr // 1000
        a = g_true[::step, 0] * (1.0 - truth.auto_makeup)
        b = g_fit[::step, 0] * (1.0 - m.auto_makeup)
        n = min(a.size, b.size)
        return float(np.sqrt(np.mean((a[:n] - b[:n]) ** 2)))

    def case(self, name: str):
        truth, beh = CASES[name]
        true_topo = truth.topology
        out = {}
        # declared with the truth's topology
        proj = self.project(name + "_decl", truth, beh, true_topo)
        s = self.run_finalize(proj)
        out["declared"] = s
        out["declared_rmse"] = self.closed_loop_gr_rmse(proj, truth)
        out["declared_model"] = json.loads((proj / "deliverables" / "model.json").read_text())
        # auto (the fit of the declared topology is cached in a project of its own; here both are fitted)
        proj = self.project(name + "_auto", truth, beh, None)
        s = self.run_finalize(proj)
        out["auto"] = s
        out["auto_rmse"] = self.closed_loop_gr_rmse(proj, truth)
        out["auto_model"] = json.loads((proj / "deliverables" / "model.json").read_text())
        td = out["declared"]["topology"]
        ta = out["auto"]["topology"]
        print(f"\n[{name}] declared {td['value']} ({td['source']}) closed-loop GR RMSE vs truth "
              f"{out['declared_rmse']:.3f} dB, {out['declared']['_seconds']:.0f} s"
              f"\n[{name}] auto -> {ta['value']} ({ta['source']}); static RMSE {ta['static_rmse']}; "
              f"dynamic RMSE {ta['dynamic_rmse']}; margin {ta['margin']}; GR RMSE vs truth "
              f"{out['auto_rmse']:.3f} dB, {out['auto']['_seconds']:.0f} s")
        if OUT is not None:
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / f"topology_{name}.json").write_text(json.dumps(
                {k: ({kk: vv for kk, vv in v.items() if kk != "_text"} if isinstance(v, dict) and k in ("declared", "auto") else v)
                 for k, v in out.items()}, indent=1, default=str), encoding="utf-8")
        self.results[name] = out
        return out, true_topo

    def check(self, name: str, rmse_tol: float):
        out, true_topo = self.case(name)
        td, ta = out["declared"]["topology"], out["auto"]["topology"]
        self.assertEqual((td["value"], td["source"]), (true_topo, "declared"))
        self.assertEqual(out["declared_model"]["topology"], true_topo)
        self.assertEqual(out["auto_model"]["topology"], ta["value"])
        # auto never picks the wrong topology (ambiguous keeps feed-forward and is allowed)
        self.assertIn(ta["source"], ("detected", "ambiguous"))
        if ta["source"] == "detected":
            self.assertEqual(ta["value"], true_topo, ta)
        else:
            self.assertEqual(ta["value"], "feedforward")
        # both static RMSEs are reported; both dynamic ones in auto
        for k in ("feedforward", "feedback"):
            self.assertIsNotNone(ta["static_rmse"][k])
            self.assertIsNotNone(ta["dynamic_rmse"][k], ta)
        # the declared fit reproduces the truth in closed loop (the FF-on-FF tolerance)
        self.assertLess(out["declared_rmse"], rmse_tol, f"{name} declared closed-loop GR RMSE")
        if CASES[name][1] == "opto":
            # QC N4: auto fits both topologies from one cache; the main-probe trace of each has its own file
            cache = self.root / (name + "_auto") / "cache"
            fb_files = list(cache.glob("maintrace_fb_*.npz"))
            ff_files = [q for q in cache.glob("maintrace_*.npz") if not q.name.startswith("maintrace_fb_")]
            self.assertTrue(fb_files and ff_files, sorted(q.name for q in cache.glob("*.npz")))
        html = (self.root / (name + "_decl") / "deliverables" / "report.html").read_text(encoding="utf-8")
        self.assertIn("<h2>Topology</h2>", html)
        self.assertIn("declared", html)
        self.assertLess(html.index("<h2>Topology</h2>"), html.index("<h2>Model</h2>"))

    def test_ff_single(self):
        self.check("ff_single", 0.2)

    def test_fb_single(self):
        self.check("fb_single", 0.2)

    def test_ff_opto(self):
        self.check("ff_opto", 1.0)

    def test_fb_opto(self):
        self.check("fb_opto", 1.0)

    def test_fb_with_auto_makeup_is_not_detected_as_feedforward(self):
        """Revision 10 QC B1: a feedback unit whose static fit has auto_makeup != 0 is scored in one unit,
        so the closed-loop comparison does not hand feed-forward the win."""
        out, true_topo = self.case("fb_auto_makeup")
        ta = out["auto"]["topology"]
        # the feedback fit (scored against feed-forward in the auto decision) must carry the auto makeup
        self.assertGreater(out["declared_model"]["auto_makeup"], 0.05, "the static fit must see the auto makeup")
        self.assertFalse(ta["value"] == "feedforward" and ta["source"] == "detected", ta)
        self.assertEqual(out["declared"]["topology"]["value"], "feedback")
        self.assertLess(out["declared_rmse"], 0.15)          # gain-change units; QC rescore 0.044
        self.assertLess(out["auto_rmse"], 0.2)               # QC rescore 0.062

    def test_feedforward_declared_equals_absent_on_a_feedforward_project(self):
        """FF identity: `feedforward` declared and no declaration at all (auto, which keeps the feed-forward
        fit) deliver the same model on a feed-forward unit."""
        truth, beh = CASES["ff_single"]
        a = self.project("ident_decl", truth, beh, "feedforward")
        b = self.project("ident_absent", truth, beh, None)
        self.run_finalize(a)
        self.run_finalize(b)
        # the take analysis (deterministic) and the static part of the delivered model are identical; the
        # release fits are wall-clock budgeted GPU searches, so their numbers are not bit-reproducible
        ta = json.loads((a / "takes" / "01_ref" / "analysis" / "model.json").read_text())
        tb = json.loads((b / "takes" / "01_ref" / "analysis" / "model.json").read_text())
        self.assertEqual(ta, tb)
        self.assertEqual(ta["topology"], "feedforward")
        ma = json.loads((a / "deliverables" / "model.json").read_text())
        mb = json.loads((b / "deliverables" / "model.json").read_text())
        for k in ("topology", "detector", "threshold_db", "ratio", "knee_db", "makeup_db", "auto_makeup", "curve",
                  "ratio_curve", "sidechain_filters", "stereo_link", "output_stage", "hysteresis_db"):
            self.assertEqual(ma[k], mb[k], k)
        sa = json.loads((a / "deliverables" / "summary.json").read_text())["topology"]
        sb = json.loads((b / "deliverables" / "summary.json").read_text())["topology"]
        self.assertEqual((sa["value"], sa["source"]), ("feedforward", "declared"))
        self.assertEqual(sb["value"], "feedforward")

    def test_changed_declaration_refits_and_same_declaration_is_cached(self):
        """Every finalize cache key holds the topology: a changed declaration refits (no cached fit is
        reused), the same declaration again reuses them."""
        truth, beh = CASES["ff_single"]
        proj = self.project("recache", truth, beh, "feedforward")
        s1 = self.run_finalize(proj)
        self.assertEqual(s1["topology"]["value"], "feedforward")
        self.assertNotIn(": cached", s1["_text"])
        pj = proj / "project.json"
        j = json.loads(pj.read_text())
        j["questionnaire"]["topology"] = "feedback"
        pj.write_text(json.dumps(j), encoding="utf-8")
        s2 = self.run_finalize(proj)
        self.assertEqual((s2["topology"]["value"], s2["topology"]["source"]), ("feedback", "declared"))
        self.assertEqual(json.loads((proj / "deliverables" / "model.json").read_text())["topology"], "feedback")
        self.assertNotIn("opto K=2 +dose: cached", s2["_text"])
        s3 = self.run_finalize(proj)
        self.assertIn("opto K=2 +dose: cached", s3["_text"])
        self.assertEqual(s3["topology"]["value"], "feedback")


if __name__ == "__main__":
    unittest.main()
