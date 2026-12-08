"""Tests for the batched torch control-rate simulation and closed-loop refinement (complens.dynamics_torch).

Parity with the numpy path (``fit_dynamics.simulate_dynamics``, ``opto_fit.closed_loop_refine``):

* the simulator, CPU float64: 1e-9 dB on every release mode (single, single + linear release, dual, auto,
  opto sum / max with every opto refinement), feed-forward and feedback, peak and RMS detector, hard /
  quadratic / smooth knee and the measured curve with its ratio / knee trim;
* the simulator, CUDA float32 (skipped without CUDA): 2e-3 dB on swings of about 40 dB;
* each member of a batch matches its own numpy run (members differ in their time constants);
* the refinement: the teacher-forced score of the batched search equals the numpy ``before`` (CPU
  float64, 1e-9 dB; CUDA 1e-3 dB), it removes the teacher-forcing bias of ``test_topology.RefinementTests``,
  is never worse than the teacher-forced fit and keeps the fit at a zero budget.
"""

from __future__ import annotations

import dataclasses
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from complens import dynamics_torch as dtc  # noqa: E402
from complens import opto_fit as of  # noqa: E402
from complens.fit_dynamics import simulate_dynamics  # noqa: E402
from complens.model import CompressorParams  # noqa: E402
from test_opto import make_trace  # noqa: E402

HAS_CUDA = torch.cuda.is_available()
CPU_TOL = 1e-9
CUDA_TOL = 2e-3

CURVE = [[-12.0, 0.0], [-4.0, 0.3], [0.0, 1.5], [6.0, 5.2], [20.0, 15.0], [40.0, 30.5]]
OPTO = dict(release_mode="opto", opto_weights=[0.7, 0.25, 0.05], opto_charge_ms=[3.0, 150.0, 3000.0],
            opto_release_ms=[40.0, 900.0, 5000.0])


def base(**kw) -> CompressorParams:
    d = dict(threshold_db=-28.0, ratio=4.0, knee_db=6.0, attack_ms=4.0, release_ms=120.0,
             detector_release_ms=8.0, rms_window_ms=6.0)
    d.update(kw)
    return CompressorParams(**d)


MODES = {
    "single": dict(release_mode="single"),
    "single_lin": dict(release_mode="single", release_ms=400.0, release_lin_db_s=35.0),
    "dual": dict(release_mode="dual", release_fast_ms=60.0, release_slow_ms=1500.0, release_fast_fraction=0.6),
    "auto": dict(release_mode="auto", release_fast_ms=50.0, release_slow_ms=1200.0, release_memory_ms=800.0,
                 release_auto_depth=0.8, release_auto_curve=1.3),
    "opto2": dict(OPTO, opto_weights=[0.8, 0.2], opto_charge_ms=[3.0, 200.0], opto_release_ms=[50.0, 2000.0]),
    "opto3_dose": dict(OPTO, opto_dose_k=3.0),
    "opto3_ext": dict(OPTO, opto_dose_k=2.0, opto_level_k=0.5, opto_hist_k=0.8, opto_hist_mid=True,
                      opto_creep=0.1, opto_lin_db_s=4.0),
    "opto3_lvl_only": dict(OPTO, opto_level_k=0.7),
    "opto_max": dict(OPTO, opto_weights=[1.0, 0.6], opto_charge_ms=[3.0, 200.0],
                     opto_release_ms=[60.0, 1500.0], opto_combine="max", opto_dose_k=1.5),
}

STATICS = {
    "quad": {},
    "hard": dict(knee_db=0.0),
    "smooth": dict(knee_shape="smooth"),
    "curve": dict(curve=CURVE, ratio_ref=4.0, knee_ref=6.0),
    "curve_trim": dict(curve=CURVE, ratio=6.0, ratio_ref=4.0, knee_db=10.0, knee_ref=6.0),
}


def timelines(S: int, T: int, seed: int = 3) -> list[list[float]]:
    rng = np.random.default_rng(seed)
    out = []
    for s in range(S):
        n = T - 37 * s
        lv = np.full(n, -70.0)
        i = 20
        while i < n:
            m = int(rng.integers(20, 600))
            lv[i:i + m] = rng.uniform(-45.0, -2.0)
            i += m + int(rng.integers(0, 400))
        out.append(lv.tolist())
    return out


def numpy_ref(levels, p, off=0.0) -> list[np.ndarray]:
    return [simulate_dynamics(lv, p, 1000.0, level_offset_db=off) for lv in levels]


class SimulatorParityTests(unittest.TestCase):
    LV = timelines(3, 2500)

    def check(self, device: str, tol: float, levels=None):
        levels = levels or self.LV
        worst = 0.0
        for mname, mode in MODES.items():
            for sname, st in STATICS.items():
                for topo in ("feedforward", "feedback"):
                    for det in ("peak", "rms"):
                        p = base(**{**st, **mode}, topology=topo, detector=det)
                        ref = numpy_ref(levels, p, off=-0.4)
                        got = dtc.simulate_batch(levels, [p], 1000.0, level_offset_db=-0.4, device=device)[0]
                        for s, r in enumerate(ref):
                            err = float(np.max(np.abs(got[s, :r.size] - r)))
                            worst = max(worst, err)
                            self.assertLess(err, tol, f"{mname} {sname} {topo} {det} timeline {s}: {err:.3g} dB")
        return worst

    def test_cpu_float64(self):
        self.check("cpu", CPU_TOL, levels=[lv[:700] for lv in self.LV])

    @unittest.skipUnless(HAS_CUDA, "no CUDA")
    def test_cuda_float32(self):
        worst = self.check("cuda", CUDA_TOL)
        print(f"\n[dynamics_torch] CUDA float32 worst |GR error| {worst:.2e} dB")

    def test_members_of_a_batch_are_independent(self):
        p = base(**MODES["opto3_dose"], topology="feedback", curve=CURVE, ratio_ref=4.0, knee_ref=6.0)
        ps = [dataclasses.replace(p, attack_ms=p.attack_ms * f, opto_release_ms=[r * f for r in p.opto_release_ms],
                                  opto_weights=[0.6 + 0.05 * k, 0.35 - 0.05 * k, 0.05])
              for k, f in enumerate((0.5, 1.0, 2.0, 4.0))]
        levels = [lv[:900] for lv in self.LV]
        devs = ["cpu"] + (["cuda"] if HAS_CUDA else [])
        for dev in devs:
            got = dtc.simulate_batch(levels, ps, 1000.0, device=dev)
            for i, q in enumerate(ps):
                for s, r in enumerate(numpy_ref(levels, q)):
                    tol = CPU_TOL if dev == "cpu" else CUDA_TOL
                    self.assertLess(float(np.max(np.abs(got[i, s, :r.size] - r))), tol, f"{dev} member {i}")

    def test_a_batch_needs_one_static_part(self):
        p = base()
        with self.assertRaises(ValueError):
            dtc.BatchSim([p, dataclasses.replace(p, threshold_db=-20.0)], 1000.0, torch.device("cpu"),
                         torch.float64)
        with self.assertRaises(ValueError):
            dtc.BatchSim([p, dataclasses.replace(p, topology="feedback")], 1000.0, torch.device("cpu"),
                         torch.float64)
        dtc.BatchSim([p, dataclasses.replace(p, attack_ms=9.0, release_ms=50.0)], 1000.0, torch.device("cpu"),
                     torch.float64)


class RefineParityTests(unittest.TestCase):
    """The batched refinement against ``opto_fit.closed_loop_refine`` (the numpy path)."""

    PIECES = [(0.2, -60.0, "initial_rest", "initial")] + [
        x for lv in (-10.0, -16.0, -10.0, -22.0) for x in ((0.8, lv, "burst", "matrix"), (3.0, -60.0, "tail", "matrix"))]

    def setup_case(self, ratio=4.0, curve=None):
        tr = make_trace(self.PIECES)
        b = dict(threshold_db=-30.0, ratio=ratio, knee_db=0.0, attack_ms=20.0, release_ms=300.0, topology="feedback")
        if curve:
            b.update(curve=curve, ratio_ref=ratio, knee_ref=0.0)
        truth = CompressorParams(**b)
        g = simulate_dynamics(tr.level_db.tolist(), truth, 1000.0)
        tr.gr = g.copy()
        of._finish_masks(tr)
        return tr, truth, g

    def test_teacher_forced_score_matches_numpy(self):
        tr, truth, _ = self.setup_case(curve=[[-10, 0], [0, 0], [10, 30], [40, 120]])
        v = of.make_variant("single")
        x = np.log([9.0, 250.0])
        ref = of.closed_loop_refine(v, x, tr, truth, 0.3, 1e-3, min_evals=1)        # one evaluation
        for dev, tol in (("cpu", CPU_TOL),) + ((("cuda", 1e-3),) if HAS_CUDA else ()):
            r = of.closed_loop_refine(v, x, tr, truth, 0.3, 1e-3, min_evals=1, device=dev)
            self.assertAlmostEqual(r["before"], ref["before"], delta=tol, msg=dev)
            self.assertEqual(set(ref) - set(r), set(), dev)          # the numpy result keys are all there
            self.assertEqual((r["snippets"], r["snippet_steps"], r["groups"]),
                             (ref["snippets"], ref["snippet_steps"], ref["groups"]))

    def test_bias_is_removed(self):
        devs = ["cpu"] + (["cuda"] if HAS_CUDA else [])
        for ratio, curve in ((4.0, None), (4.0, [[-10, 0], [0, 0], [10, 30], [40, 120]])):
            tr, truth, g = self.setup_case(ratio, curve)
            v = of.make_variant("single")
            prob = of.Problem([tr], [of.Sim(tr, truth, 0.0)], weighting="rmse")
            x, _, _ = of.optimise(v, prob, np.random.default_rng(1), n_rand=200, n_starts=2, nm_iter=150)
            d0 = of.unpack(v, x)
            for dev in devs:
                tag = f"{dev} ratio {ratio:g} curve {bool(curve)}"
                r = of.closed_loop_refine(v, x, tr, truth, 0.0, 30.0, device=dev)
                d1 = of.unpack(v, r["x"])
                e1 = float(np.sqrt(np.mean((simulate_dynamics(tr.level_db.tolist(), of.to_params(v, d1, truth),
                                                               1000.0) - g) ** 2)))
                print(f"\n[batched refine {tag}] attack {d0['attack_ms']:.2f} -> {d1['attack_ms']:.3f} ms (true 20), "
                      f"release {d1['release_ms']:.2f} ms (true 300), closed-loop RMSE {e1:.4f} dB, "
                      f"{r['evals']} candidates, {r['rounds']} rounds, {r['seconds']:.1f} s")
                self.assertLess(d0["attack_ms"], 12.0, tag)
                self.assertTrue(r["applied"], tag)
                self.assertTrue(r["converged"], tag)
                self.assertAlmostEqual(d1["attack_ms"], 20.0, delta=0.5, msg=tag)
                self.assertAlmostEqual(d1["release_ms"], 300.0, delta=5.0, msg=tag)
                self.assertLess(e1, 0.05, tag)
                self.assertLessEqual(r["after"], r["before"])

    def test_never_worse_and_zero_budget_keeps_the_fit(self):
        tr, truth, _ = self.setup_case()
        v = of.make_variant("single")
        x = np.log([20.0, 300.0])
        r = of.closed_loop_refine(v, x, tr, truth, 0.0, 5.0, device="cpu")
        self.assertLessEqual(r["after"], r["before"] + 1e-12)
        np.testing.assert_allclose(of.unpack(v, r["x"])["attack_ms"], 20.0, rtol=0.02)
        r0 = of.closed_loop_refine(v, x, tr, truth, 0.0, 0.0, device="cpu")
        self.assertFalse(r0["applied"])
        np.testing.assert_array_equal(r0["x"], x)


if __name__ == "__main__":
    unittest.main()
