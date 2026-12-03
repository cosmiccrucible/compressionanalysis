"""Tests for the torch (GPU) opto simulator, objectives and fitter (complens.opto_torch).

CPU tests run in float64 and check the simulator against ``opto_fit.predict`` to 1e-9 dB (the
requirement is 1e-4 dB), the objectives against ``opto_fit.Problem.rmse`` to 1e-9, the
autograd gradients (including the stepped level-attack recursion) against finite differences and
a short fit on a synthetic trace. CUDA tests (float32: 1e-3 dB) are skipped without CUDA.
"""

from __future__ import annotations

import json
import math
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import torch

from complens import opto_fit as of
from complens import opto_torch as ot
from complens.model import CompressorParams

SR = 48000
CREST = 20.0 * math.log10(math.sqrt(2.0))
HAS_CUDA = torch.cuda.is_available()

VARIANTS = [
    dict(kind="opto", k=2), dict(kind="opto", k=3), dict(kind="opto", k=3, dose=True),
    dict(kind="opto", k=3, lvl=True), dict(kind="opto", k=3, hist=True),
    dict(kind="opto", k=3, dose=True, lvl=True, hist=True),
    dict(kind="opto", k=3, dose=True, lvl=True, hist=True, mid=True),
    dict(kind="opto", k=3, dose=True, creep=True),
    dict(kind="opto", k=3, dose=True, lvl=True, hist=True, creep=True, mid=True),
    dict(kind="opto", k=2, lin=True), dict(kind="opto", k=3, dose=True, lin=True),
    dict(kind="opto_max", k=2), dict(kind="opto_max", k=2, dose=True),
    dict(kind="opto_max", k=2, dose=True, lin=True),
    dict(kind="single", k=1), dict(kind="combined", k=1),
]


def static_params() -> CompressorParams:
    p = CompressorParams()
    p.threshold_db = -25.0
    p.ratio = 4.35
    p.knee_db = 4.5
    p.attack_ms = 12.0
    p.sidechain_filters = [{"kind": "highpass", "freq_hz": 80.0, "q": 0.5, "gain_db": 0.0}]
    return p


def make_trace(pieces: list[tuple[float, float, str, str]]) -> of.Trace:
    counts = [int(round(d * of.GRID_HZ)) for d, _, _, _ in pieces]
    i0 = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
    n = int(sum(counts))
    lv = np.array([of.SILENCE_DB if l is None else l + CREST for _, l, _, _ in pieces])
    tr = of.Trace(name="syn", t0_s=0.0, gr=np.zeros(n), level_db=np.repeat(lv, counts),
                  seg_i0=i0, seg_n=np.array(counts, dtype=np.int64), seg_level=lv,
                  seg_kind=[k for _, _, k, _ in pieces],
                  seg_cell=[f"{g}_{i}" for i, (_, _, _, g) in enumerate(pieces)],
                  seg_group=[g for _, _, _, g in pieces], seg_id=[f"s{i}" for i in range(len(pieces))],
                  analysis={"cells": []}, manifest={"sample_rate": SR})
    of._finish_masks(tr)
    return tr


def probe_like_pieces() -> list[tuple[float, float, str, str]]:
    P = -45.0
    out = [(1.0, -20.0, "reference_tone", "initial"), (4.0, P, "initial_rest", "initial")]
    for lvl, dur in ((-18.0, 0.2), (-24.0, 2.0), (-18.0, 3.0), (-24.0, 0.2)):
        out += [(0.05, lvl, "ref_burst", "matrix"), (4.0, P, "ref_tail", "matrix"),
                (dur, lvl, "burst", "matrix"), (5.0, P, "tail", "matrix")]
    out += [(3.0, -18.0, "hard_burst", "gap"), (0.5, P, "pilot_gap", "gap"),
            (0.2, -24.0, "probe_burst", "gap"), (4.0, P, "tail", "gap")]
    for _ in range(4):
        out += [(0.2, -24.0, "train_burst", "train"), (0.3, P, "train_gap", "train")]
    out += [(4.0, P, "tail", "train"), (2.0, -18.0, "step_a", "step"), (3.0, -24.0, "step_b", "step"),
            (4.0, P, "tail", "step"), (1.5, -21.0, "random_seq", "random"), (0.4, -30.0, "random_seq", "random"),
            (1.0, -19.0, "random_seq", "random"), (3.0, P, "tail", "random")]
    return out


def add_t90_cells(tr: of.Trace, pred: np.ndarray) -> None:
    cells = []
    for k, kind in enumerate(tr.seg_kind):
        if kind in ("burst", "probe_burst") and tr.seg_group[k] in ("matrix", "gap"):
            e = int(tr.seg_i0[k] + tr.seg_n[k])
            cells.append({"cell": tr.seg_cell[k], "end_gr_db": float(np.mean(pred[e - 5:e - 1])),
                          "t90_ms": of._t90_pred_ms(pred, e, int(tr.seg_n[k + 1])) * 1.2})
    tr.analysis = {"cells": cells}


def random_x(v: of.Variant, n: int, seed: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lo, hi = np.array(v.lo), np.array(v.hi)
    return lo + rng.random((n, lo.size)) * (hi - lo)


def synthetic_problem(objective: str = "logtime_t90", holdout: bool = False, with_main: bool = False):
    tr = make_trace(probe_like_pieces())
    static = static_params()
    sim = of.Sim(tr, static, -0.2)
    v = of.make_variant("opto", 3, dose=True)
    truth = {"attack_ms": 14.0, "tau_r1_ms": 35.0, "f2": 0.3, "tau_c2_ms": 300.0, "tau_r2_ms": 700.0,
             "f3": 0.2, "tau_c3_ms": 3000.0, "tau_r3_ms": 3000.0, "k_dose": 2.0}
    rng = np.random.default_rng(3)
    tr.gr = of.predict(v, sim, truth) + 0.05 * rng.standard_normal(tr.n)
    add_t90_cells(tr, of.predict(v, sim, truth))
    mains = None
    if with_main:
        # a main-probe-like term: constant-target pieces, plateau windows inside them
        cnt = np.array([300, 200, 800, 250, 600, 150, 900], dtype=np.int64)
        i0 = np.concatenate([[0], np.cumsum(cnt)[:-1]]).astype(np.int64)
        u = np.array([0.0, 8.0, 0.0, 14.0, 3.0, 0.0, 6.0])
        msim = of.Sim(None, None, 0.0, 1e-12, i0=i0, cnt=cnt, u=u, n=int(cnt.sum()))
        gr = of.predict(v, msim, truth) + 0.05 * rng.standard_normal(msim.n)
        idx = np.arange(20, msim.n - 5)
        w = 1.0 / (rng.random(idx.size) * 0.5 + 0.05)
        pa = np.array([100, 350, 700, 1600, 2500])
        pb = pa + np.array([30, 60, 100, 3, 200])
        pval = np.array([gr[a:b].mean() for a, b in zip(pa, pb)])
        mains = [types.SimpleNamespace(sim=msim, gr=gr, idx=idx, w=w, wsum=float(w.sum()), pa=pa, pb=pb,
                                       pval=pval)]
    prob = of.Problem([tr], [sim], use_holdout=holdout, weighting=objective, mains=mains, t90_mu=2.0)
    return tr, sim, prob


class ParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tr = make_trace(probe_like_pieces())
        cls.sim = of.Sim(cls.tr, static_params(), -0.2, 1e-12)

    def _parity(self, dev: str, dtype: torch.dtype, tol: float) -> dict[str, float]:
        out = {}
        for kw in VARIANTS:
            v = of.make_variant(**kw)
            X = random_x(v, 4)
            got = ot.predict_population(self.sim, v, X, device=dev, dtype=dtype)
            worst = 0.0
            for i in range(X.shape[0]):
                ref = of.predict(v, self.sim, of.unpack(v, X[i]))
                worst = max(worst, float(np.max(np.abs(got[i] - ref))))
            out[v.name] = worst
            self.assertLess(worst, tol, f"{v.name}: {worst:.3e} dB")
        return out

    def test_predictions_match_numpy_float64_cpu(self):
        w = self._parity("cpu", torch.float64, 1e-9)
        print(f"max |torch - numpy| over variants, float64 CPU: {max(w.values()):.2e} dB")

    @unittest.skipUnless(HAS_CUDA, "no CUDA")
    def test_predictions_match_numpy_float32_cuda(self):
        w = self._parity("cuda", torch.float32, 1e-3)
        print(f"max |torch - numpy| over variants, float32 CUDA: {max(w.values()):.2e} dB")

    def test_main_like_segments_cpu(self):
        cnt = np.array([300, 200, 800, 250, 600, 150, 900], dtype=np.int64)
        i0 = np.concatenate([[0], np.cumsum(cnt)[:-1]]).astype(np.int64)
        msim = of.Sim(None, None, 0.0, 1e-12, i0=i0, cnt=cnt, u=np.array([0.0, 8.0, 0.0, 14.0, 3.0, 0.0, 6.0]),
                      n=int(cnt.sum()))
        for kw in VARIANTS[:13:3]:
            v = of.make_variant(**kw)
            X = random_x(v, 3, seed=8)
            got = ot.predict_population(msim, v, X, device="cpu", dtype=torch.float64)
            for i in range(3):
                ref = of.predict(v, msim, of.unpack(v, X[i]))
                self.assertLess(float(np.max(np.abs(got[i] - ref))), 1e-9)

    def test_unsupported_kind_raises(self):
        v = of.make_variant("dual")
        with self.assertRaises(ValueError):
            ot.predict_population(self.sim, v, random_x(v, 1), device="cpu")


class ObjectiveTests(unittest.TestCase):
    def _equal(self, dev: str, dtype: torch.dtype, tol: float):
        for objective, holdout, main in (("rmse", False, False), ("logtime_t90", False, False),
                                         ("logtime_t90", True, False), ("logtime_t90", False, True)):
            tr, sim, prob = synthetic_problem(objective, holdout, main)
            if objective == "logtime_t90":
                self.assertGreaterEqual(len(prob.specs[0]), 3)
            tp = ot.TorchProblem(prob, dev, dtype, tol=1e-12)
            for kw in (VARIANTS[2], VARIANTS[5], VARIANTS[8], VARIANTS[12], VARIANTS[15]):
                v = of.make_variant(**kw)
                X = random_x(v, 4, seed=21)
                got = tp.objective_np(X, v)
                ref = np.array([prob.rmse(v, of.unpack(v, x)) for x in X])
                self.assertLess(float(np.max(np.abs(got - ref) / ref)), tol,
                                f"{objective} holdout={holdout} main={main} {v.name}: {got} vs {ref}")

    def test_objective_equals_numpy_cpu_float64(self):
        self._equal("cpu", torch.float64, 1e-9)

    @unittest.skipUnless(HAS_CUDA, "no CUDA")
    def test_objective_equals_numpy_cuda_float32(self):
        self._equal("cuda", torch.float32, 2e-4)

    def test_objective_zero_noise_free_at_truth(self):
        tr = make_trace(probe_like_pieces())
        sim = of.Sim(tr, static_params(), -0.2)
        v = of.make_variant("opto", 2, False)
        truth = {"attack_ms": 14.0, "tau_r1_ms": 35.0, "w2": 0.45, "tau_c2_ms": 1500.0, "tau_r2_ms": 2200.0}
        pred = of.predict(v, sim, truth)
        tr.gr = pred.copy()
        add_t90_cells(tr, pred)
        for c in tr.analysis["cells"]:
            c["t90_ms"] /= 1.2
        prob = of.Problem([tr], [sim], weighting="logtime_t90")
        tp = ot.TorchProblem(prob, "cpu", torch.float64, tol=1e-12)
        x = np.log([truth[n] for n in v.names])
        self.assertLess(float(tp.objective_np(x, v)[0]), 1e-9)
        slower = x.copy()
        slower[v.names.index("tau_r2_ms")] += math.log(2.0)
        self.assertGreater(float(tp.objective_np(slower, v)[0]), 0.2)


class GradientTests(unittest.TestCase):
    def test_step_adjoint_matches_autograd_cpu(self):
        """The hand-written adjoint of the stepped recursion equals autograd through plain ops."""
        torch.manual_seed(0)
        P, J = 5, 70
        o0 = (torch.rand(P, dtype=torch.float64) * 8.0 + 0.5).requires_grad_(True)
        c = (torch.rand(P, dtype=torch.float64) + 0.2).requires_grad_(True)
        for hist in (False, True):
            g = -(torch.rand(J, P, dtype=torch.float64) * 0.2 + 0.02) if hist else -(torch.rand(P, dtype=torch.float64) * 0.2 + 0.02)
            g = g.requires_grad_(True)
            traj = ot._StepFn.apply(o0, c, g, J, 0.0)
            w = torch.rand_like(traj)
            (traj * w).sum().backward()
            ga = [t.grad.clone() for t in (o0, c, g)]
            for t in (o0, c, g):
                t.grad = None
            o, outs = o0, []
            for j in range(J):
                o = o * torch.exp((g[j] if hist else g) * (1.0 + c * o))
                outs.append(o)
            (torch.stack(outs) * w).sum().backward()
            for a, t in zip(ga, (o0, c, g)):
                self.assertTrue(torch.allclose(a, t.grad, rtol=1e-9, atol=1e-12), (hist, a, t.grad))
            for t in (o0, c, g):
                t.grad = None

    def test_objective_gradient_matches_finite_difference(self):
        tr, sim, prob = synthetic_problem("logtime_t90", False, True)
        tp = ot.TorchProblem(prob, "cpu", torch.float64, tol=1e-12)
        v = of.make_variant("opto", 3, dose=True, lvl=True, hist=True)
        x0 = np.log([20.0, 40.0, 0.3, 300.0, 700.0, 0.2, 3000.0, 3000.0, 2.0, 1.5, 0.8])
        x = torch.as_tensor(x0[None, :]).clone().requires_grad_(True)
        tp.mse(x, v, grad=True, soft_t90=False).sum().backward()
        g = x.grad.numpy()[0]
        fd = np.zeros_like(g)
        for i in range(g.size):
            h = 1e-5
            xp, xm = x0.copy(), x0.copy()
            xp[i] += h
            xm[i] -= h
            with torch.no_grad():
                fp = tp.mse(torch.as_tensor(xp[None, :]), v).item()
                fm = tp.mse(torch.as_tensor(xm[None, :]), v).item()
            fd[i] = (fp - fm) / (2 * h)
        scale = np.max(np.abs(fd))
        self.assertLess(float(np.max(np.abs(g - fd))) / scale, 2e-2, (g, fd))


class FitterTests(unittest.TestCase):
    def test_search_recovers_synthetic_truth(self):
        tr = make_trace(probe_like_pieces())
        sim = of.Sim(tr, static_params(), -0.2)
        v = of.make_variant("opto", 2, False)
        truth = {"attack_ms": 14.0, "tau_r1_ms": 35.0, "w2": 0.45, "tau_c2_ms": 1500.0, "tau_r2_ms": 2200.0}
        tr.gr = of.predict(v, sim, truth)
        prob = of.Problem([tr], [sim])
        tp = ot.TorchProblem(prob, "cpu", torch.float64, tol=1e-9)
        b = ot.Budget(seconds=25.0, pop=192, n_init=768, n_strategies=3, polish_iters=15, n_polish=1)
        x, f, ne = ot.search(tp, v, np.random.default_rng(5), b)
        self.assertLess(f, 0.05)
        self.assertGreater(ne, 1000)
        got = of.unpack(v, x)
        for name, val in truth.items():
            self.assertAlmostEqual(math.log(got[name] / val), 0.0, delta=0.25, msg=name)

    def test_fit_one_result_structure_matches_numpy(self):
        tr = make_trace(probe_like_pieces())
        static = static_params()
        sim = of.Sim(tr, static, 0.0)
        v = of.make_variant("opto", 2, False)
        tr.gr = of.predict(v, of.Sim(tr, static, of.sine_detector_offset_db(static, SR)),
                           {"attack_ms": 14.0, "tau_r1_ms": 35.0, "w2": 0.45, "tau_c2_ms": 1500.0,
                            "tau_r2_ms": 2200.0})
        got = ot.fit_one(tr, static, "rmse", 0, "opto", 2, False, 1, True, device="cpu", budget_s=6.0)
        sim2 = of.Sim(tr, static, of.sine_detector_offset_db(static, SR))
        ref_keys = (set(of.evaluate(v, np.array(got["theta"]), tr, sim2)) | set(of.info_criteria(1.0, 10, 5))
                    | {"bic_plain_mse", "name", "kind", "k", "dose", "objective_value", "theta", "seconds", "evals"})
        self.assertTrue(ref_keys <= set(got), ref_keys - set(got))
        self.assertAlmostEqual(got["objective_value"], of.Problem([tr], [sim2]).rmse(v, got["params"]), places=9)
        self.assertLess(got["objective_value"], 0.1)
        # the numpy report / model writers accept the result
        model = of.to_params(v, got["params"], static)
        self.assertEqual(model.release_mode, "opto")
        self.assertEqual(len(model.opto_weights), 2)

    def test_polish_improves_or_keeps(self):
        tr, sim, prob = synthetic_problem("logtime_t90", False, False)
        tp = ot.TorchProblem(prob, "cpu", torch.float64, tol=1e-9)
        v = of.make_variant("opto", 3, dose=True)
        lo, span = np.array(v.lo), np.array(v.hi) - np.array(v.lo)
        z0 = np.clip((np.log([22.0, 30.0, 0.35, 260.0, 800.0, 0.25, 2500.0, 3500.0, 3.0]) - lo) / span, 0, 1)
        f0 = float(tp.objective_np(lo + z0 * span, v)[0])
        import time
        z1, f1, ne = ot.polish(tp, v, z0, lo, span, deadline=time.time() + 60.0, iters=15)
        self.assertLessEqual(f1, f0)
        self.assertLess(f1, f0 * 0.98)
        self.assertGreater(ne, 3)

    def test_engine_and_device_resolution(self):
        self.assertEqual(of.resolve_engine("numpy"), "numpy")
        self.assertEqual(of.resolve_engine("auto"), "torch" if HAS_CUDA else "numpy")
        self.assertEqual(ot.resolve_device("cpu").type, "cpu")
        self.assertEqual(ot.resolve_device("auto").type, "cuda" if HAS_CUDA else "cpu")
        with self.assertRaises(ValueError):
            of.resolve_engine("gpu")

    @unittest.skipUnless(HAS_CUDA, "no CUDA")
    def test_cuda_search_small(self):
        tr, sim, prob = synthetic_problem("logtime_t90", False, False)
        tp = ot.TorchProblem(prob, "cuda", tol=1e-6)
        v = of.make_variant("opto", 3, dose=True, lvl=True, hist=True)
        b = ot.Budget(seconds=20.0, pop=512, n_init=1024, n_strategies=3, polish_iters=6, n_polish=1)
        x, f, ne = ot.search(tp, v, np.random.default_rng(1), b)
        ref = of.Problem([tr], [of.Sim(tr, static_params(), -0.2)], weighting="logtime_t90", t90_mu=2.0)
        self.assertAlmostEqual(ref.rmse(v, of.unpack(v, x)), f, delta=2e-3)


class ProjectAdapterTests(unittest.TestCase):
    def test_parse_variant(self):
        self.assertEqual(ot.parse_variant("opto K=3 +dose +lvl +hist"), ("opto", 3, dict(dose=True, lvl=True, hist=True)))
        self.assertEqual(ot.parse_variant("opto K=2 max +dose"), ("opto_max", 2, {"dose": True}))
        self.assertEqual(ot.parse_variant("opto K=3 +dose +lvl +hist +histmid"),
                         ("opto", 3, dict(dose=True, lvl=True, hist=True, mid=True)))
        self.assertEqual(ot.parse_variant(of.make_variant("opto_max", 2, True)), ("opto_max", 2, {"dose": True}))
        self.assertEqual(ot.parse_variant({"kind": "opto", "k": 2, "dose": True}), ("opto", 2, {"dose": True}))
        with self.assertRaises(ValueError):
            ot.parse_variant("opto K=3 +bogus")

    def test_resolve_take_and_reference_model(self):
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            for name, tid, probe, ref in (("02_ref", "ref", "main_long", True), ("03_dyn_opto", "dyn_opto", "dynamics", False)):
                d = proj / "takes" / name
                (d / "analysis").mkdir(parents=True)
                (d / "take.json").write_text(json.dumps({"id": tid, "probe": probe, "reference": ref}), encoding="utf-8")
            (proj / "plan.json").write_text(json.dumps({"takes": []}), encoding="utf-8")
            self.assertEqual(ot.resolve_project_take(proj, "dyn_opto").name, "03_dyn_opto")
            self.assertEqual(ot.resolve_project_take(proj, "03_dyn_opto").name, "03_dyn_opto")
            with self.assertRaises(ValueError):
                ot.resolve_project_take(proj, "dyn_auto")
            with self.assertRaises(ValueError):          # no model.json and no reference_model.json yet
                ot.reference_static_model(proj)
            (proj / "takes" / "02_ref" / "analysis" / "model.json").write_text("{}", encoding="utf-8")
            path, rid = ot.reference_static_model(proj)
            self.assertEqual((path.parent.parent.name, rid), ("02_ref", "ref"))
            with self.assertRaises(ValueError):          # not a dynamics take
                ot.build_project_trace(proj, "ref")


if __name__ == "__main__":
    unittest.main()
