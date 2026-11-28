"""Tests for the opto release mode (parallel branches with exposure memory) and its fitter."""

from __future__ import annotations

import math
import unittest

import numpy as np

from complens.dynamics import lockin_amp, lockin_window, recovery_times
from complens.fit_dynamics import simulate_dynamics
from complens.model import (CompressorParams, UniversalCompressor, sine_detector_offset_db,
                            target_gr)
from complens import opto_fit as of

SR = 48000
CREST = 20.0 * math.log10(math.sqrt(2.0))


def opto_params(k: int = 3, dose: float = 0.0, filters: bool = True) -> CompressorParams:
    p = CompressorParams()
    p.threshold_db = -25.0
    p.ratio = 4.35
    p.knee_db = 4.5
    p.attack_ms = 12.0
    p.release_mode = "opto"
    if k == 2:
        p.opto_weights = [0.6, 0.4]
        p.opto_charge_ms = [12.0, 900.0]
        p.opto_release_ms = [30.0, 1800.0]
    else:
        p.opto_weights = [0.5, 0.3, 0.2]
        p.opto_charge_ms = [12.0, 120.0, 4000.0]
        p.opto_release_ms = [30.0, 450.0, 2500.0]
    p.opto_dose_k = dose
    if filters:
        p.sidechain_filters = [{"kind": "highpass", "freq_hz": 80.0, "q": 0.5, "gain_db": 0.0}]
    return p


def sine_program(pieces: list[tuple[float, float]], sr: int = SR) -> np.ndarray:
    """Continuous 1 kHz sine; pieces are (seconds, RMS dBFS)."""
    parts = []
    n0 = 0
    for dur, lvl in pieces:
        n = int(round(dur * sr))
        t = (np.arange(n) + n0) / sr
        parts.append(10.0 ** (lvl / 20.0) * math.sqrt(2.0) * np.sin(2.0 * np.pi * 1000.0 * t))
        n0 += n
    return np.concatenate(parts)


def make_trace(pieces: list[tuple[float, float, str, str]]) -> of.Trace:
    """Minimal Trace from (seconds, RMS dBFS or None, kind, group) pieces (GR filled in later)."""
    counts = [int(round(d * of.GRID_HZ)) for d, _, _, _ in pieces]
    i0 = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
    n = int(sum(counts))
    lv = np.array([of.SILENCE_DB if l is None else l + CREST for _, l, _, _ in pieces])
    tr = of.Trace(name="syn", t0_s=0.0, gr=np.zeros(n), level_db=np.repeat(lv, counts),
                  seg_i0=i0, seg_n=np.array(counts, dtype=np.int64), seg_level=lv,
                  seg_kind=[k for _, _, k, _ in pieces], seg_cell=[f"{g}_{i}" for i, (_, _, _, g) in enumerate(pieces)],
                  seg_group=[g for _, _, _, g in pieces],
                  seg_id=[f"s{i}" for i in range(len(pieces))], analysis={"cells": []},
                  manifest={"sample_rate": SR})
    of._finish_masks(tr)
    return tr


def probe_like_pieces() -> list[tuple[float, float, str, str]]:
    """A compact version of the dynamics probe (rest, matrix bursts, gap test, train, steps)."""
    P = -45.0
    out = [(1.0, -20.0, "reference_tone", "initial"), (6.0, P, "initial_rest", "initial")]
    for lvl, dur in ((-18.0, 0.2), (-24.0, 2.0), (-18.0, 6.0), (-24.0, 0.2)):
        out += [(0.05, lvl, "ref_burst", "matrix"), (8.0, P, "ref_tail", "matrix"),
                (dur, lvl, "burst", "matrix"), (8.0, P, "tail", "matrix")]
    out += [(4.0, -18.0, "hard_burst", "gap"), (0.5, P, "pilot_gap", "gap"),
            (0.2, -24.0, "probe_burst", "gap"), (8.0, P, "tail", "gap")]
    for i in range(6):
        out += [(0.2, -24.0, "train_burst", "train"), (0.3, P, "train_gap", "train")]
    out += [(8.0, P, "tail", "train"),
            (3.0, -18.0, "step_a", "step"), (4.0, -24.0, "step_b", "step"), (8.0, P, "tail", "step")]
    return out


def noisy(tr: of.Trace, pred: np.ndarray, sigma: float = 0.0, seed: int = 3) -> None:
    rng = np.random.default_rng(seed)
    tr.gr = pred + sigma * rng.standard_normal(pred.size)


class OptoModelTests(unittest.TestCase):
    def test_default_params_unchanged_and_roundtrip(self):
        p = CompressorParams()
        self.assertEqual(p.release_mode, "single")
        self.assertEqual(p.opto_weights, [])
        q = CompressorParams.from_dict(opto_params(3, 2.0).to_dict())
        self.assertEqual(q.opto_release_ms, [30.0, 450.0, 2500.0])
        self.assertEqual(q.opto_dose_k, 2.0)
        old = {"release_mode": "dual", "release_fast_ms": 30.0}      # JSON from before opto
        self.assertEqual(CompressorParams.from_dict(old).opto_charge_ms, [])

    def test_invalid_opto_config_raises(self):
        p = opto_params(2)
        p.opto_release_ms = [30.0]
        with self.assertRaises(ValueError):
            UniversalCompressor(p, SR, 1)
        p = opto_params(2)
        p.opto_weights = [1.0]
        p.opto_charge_ms = [12.0]
        p.opto_release_ms = [30.0]
        p.opto_dose_k = 1.0
        with self.assertRaises(ValueError):
            UniversalCompressor(p, SR, 1)

    def test_branch_math_vs_direct_loop(self):
        """Generic path (external sidechain) equals a plain loop to 1e-9 dB; the fast path
        differs only by its 0.05 dB target look-up table (< 5e-3 dB)."""
        p = opto_params(3, dose=3.0, filters=False)
        x = sine_program([(0.15, -45.0), (0.5, -15.0), (0.3, -45.0), (0.2, -22.0), (0.3, -45.0)])
        _, gr_fast = UniversalCompressor(p, SR, 1).process(x[:, None], record_gr=True)
        _, gr_gen = UniversalCompressor(p, SR, 1).process(x[:, None], sidechain=x[:, None],
                                                          record_gr=True)
        # direct loop, written from the documented equations
        w, tc, tr = p.opto_weights, [p.attack_ms] + p.opto_charge_ms[1:], p.opto_release_ms
        ac = [1.0 - math.exp(-1.0 / (t * 0.001 * SR)) for t in tc]
        ar = [1.0 - math.exp(-1.0 / (t * 0.001 * SR)) for t in tr]
        pk = math.exp(-1.0 / (p.detector_release_ms * 0.001 * SR))
        y = [0.0, 0.0, 0.0]
        det = 0.0
        ref = np.empty(x.size)
        for i, v in enumerate(x):
            a = abs(v)
            det = a if a >= det else pk * det + (1.0 - pk) * a
            tgt = target_gr(20.0 * math.log10(max(det, 1e-9)), p)
            stretch = 1.0 + p.opto_dose_k * y[2] / max(w[2] * 10.0, 1e-6)
            ar0 = 1.0 - math.exp(-1.0 / (tr[0] * 0.001 * SR * stretch))
            new = []
            for b in range(3):
                t = w[b] * tgt
                rate = ac[b] if t > y[b] else (ar0 if b == 0 else ar[b])
                new.append(y[b] + (t - y[b]) * rate)
            y = new
            ref[i] = sum(y)
        self.assertLess(np.max(np.abs(gr_fast[:, 0] - ref)), 5e-3)
        self.assertLess(np.max(np.abs(gr_gen[:, 0] - ref)), 1e-9)
        self.assertGreater(ref.max(), 1.0)

    def test_stereo_channels_independent_state(self):
        p = opto_params(2, filters=False)
        x = sine_program([(0.2, -45.0), (0.4, -15.0), (0.2, -45.0)])
        st = np.stack([x, 0.5 * x], axis=1)
        p.stereo_link = "independent"
        _, gr = UniversalCompressor(p, SR, 2).process(st, record_gr=True)
        _, g0 = UniversalCompressor(p, SR, 1).process(x[:, None], record_gr=True)
        _, g1 = UniversalCompressor(p, SR, 1).process((0.5 * x)[:, None], record_gr=True)
        self.assertLess(np.max(np.abs(gr[:, 0] - g0[:, 0])), 1e-12)
        self.assertLess(np.max(np.abs(gr[:, 1] - g1[:, 0])), 1e-12)

    def test_duration_dependence_present(self):
        """t90 after a burst grows with burst length (plain K=2 and with dose)."""
        for dose in (0.0, 4.0):
            p = opto_params(2, dose)
            t90 = []
            for dur in (0.2, 2.0, 20.0):
                lv = [-120.0] * 10 + [-18.0 + 0.0] * int(dur * 1000) + [-45.0] * 12000
                g = simulate_dynamics(lv, p, 1000.0, level_offset_db=-0.2)
                e = 10 + int(dur * 1000)
                end = float(np.mean(g[e - 5:e - 1]))
                t90.append(recovery_times(g[e:], 1000.0, end)["t90_ms"])
            self.assertTrue(t90[0] < t90[1] < t90[2], t90)
            self.assertGreater(t90[2] / t90[0], 3.0, t90)


class ControlRateTests(unittest.TestCase):
    def test_control_rate_vs_audio_rate(self):
        """1 ms simulation from the lock-in level trace vs the 48 kHz engine: < 0.1 dB RMS."""
        p = opto_params(3, dose=2.0)
        pieces = [(0.5, -45.0), (2.0, -18.0), (1.5, -45.0), (0.2, -24.0), (1.0, -45.0),
                  (0.6, -30.0), (0.4, -20.0), (2.0, -45.0)]
        x = sine_program(pieces)
        _, gr = UniversalCompressor(p, SR, 1).process(x[:, None], record_gr=True)
        gr_audio = gr[::48, 0]
        w = lockin_window(1000.0, SR)
        amp = lockin_amp(x, 0, 1000.0, SR, w)[::48]
        level = 20.0 * np.log10(np.maximum(amp, 1e-9))
        off = sine_detector_offset_db(p, SR)
        gr_ctl = simulate_dynamics(level.tolist(), p, 1000.0, level_offset_db=off)
        mask = np.ones(level.size, dtype=bool)
        edge = 0.0
        for dur, _ in pieces[:-1]:
            edge += dur
            c = int(round(edge * 1000))
            mask[max(0, c - 5):c + 6] = False
        mask[:5] = False
        err = (gr_ctl - gr_audio[:gr_ctl.size])[mask]
        rms = float(np.sqrt(np.mean(err ** 2)))
        print(f"control-rate vs audio-rate RMS {rms:.4f} dB")
        self.assertLess(rms, 0.1, f"control-rate vs audio-rate RMS {rms:.4f} dB")
        self.assertGreater(gr_audio.max(), 3.0)
        self.assertTrue(-0.3 < off < -0.1, off)      # peak detector reads about -0.2 dB on a sine

    def test_closed_form_matches_generic_loop(self):
        """Segment closed forms (opto, dose, single, combined, dual) equal simulate_dynamics."""
        tr = make_trace(probe_like_pieces())
        static = opto_params(2)
        static.detector_release_ms = 1e-6        # no detector smoothing in the generic loop
        sim = of.Sim(tr, static, 0.0)
        lv = np.repeat(tr.seg_level, tr.seg_n).tolist()
        rng = np.random.default_rng(5)
        for kind, k, dose in [("opto", 2, False), ("opto", 2, True), ("opto", 3, False),
                              ("opto", 3, True), ("single", 1, False), ("combined", 1, False),
                              ("dual", 1, False)]:
            v = of.make_variant(kind, k, dose)
            for _ in range(2):
                x = np.array(v.lo) + rng.random(len(v.lo)) * (np.array(v.hi) - np.array(v.lo))
                d = of.unpack(v, x)
                ref = simulate_dynamics(lv, of.to_params(v, d, static), 1000.0)
                got = of.predict(v, sim, d)
                self.assertLess(float(np.max(np.abs(ref - got))), 1e-9, v.name)


class ObjectiveTests(unittest.TestCase):
    def test_logtime_t90_objective(self):
        """The t90 term is zero at the generating parameters and grows when the release changes."""
        tr = make_trace(probe_like_pieces())
        sim = of.Sim(tr, opto_params(2), -0.2)
        v = of.make_variant("opto", 2, False)
        truth = {"attack_ms": 14.0, "tau_r1_ms": 35.0, "w2": 0.45, "tau_c2_ms": 1500.0,
                 "tau_r2_ms": 2200.0}
        pred = of.predict(v, sim, truth)
        tr.gr = pred.copy()
        cells = []
        for k, kind in enumerate(tr.seg_kind):
            if kind in ("burst", "probe_burst") and tr.seg_group[k] in ("matrix", "gap"):
                e = int(tr.seg_i0[k] + tr.seg_n[k])
                g_end = float(np.mean(pred[e - 5:e - 1]))
                cells.append({"cell": tr.seg_cell[k], "end_gr_db": g_end,
                              "t90_ms": of._t90_pred_ms(pred, e, int(tr.seg_n[k + 1]))})
        tr.analysis = {"cells": cells}
        self.assertGreaterEqual(len(of.t90_specs(tr)), 3)
        prob = of.Problem([tr], [sim], weighting="logtime_t90")
        self.assertLess(prob.rmse(v, truth), 1e-9)
        slower = dict(truth, tau_r2_ms=truth["tau_r2_ms"] * 2.0)
        self.assertGreater(prob.rmse(v, slower), 0.2)
        err = of.t90_log_error(of.predict(v, sim, slower), tr)
        self.assertGreater(err["mean_abs_ln"], 0.1)
        self.assertLess(of.t90_log_error(pred, tr)["mean_abs_ln"], 1e-9)


class FitRecoveryTests(unittest.TestCase):
    def test_synthetic_k2_recovery_within_10_percent(self):
        tr = make_trace(probe_like_pieces())
        static = opto_params(2)
        sim = of.Sim(tr, static, -0.2)
        v = of.make_variant("opto", 2, False)
        truth = {"attack_ms": 14.0, "tau_r1_ms": 35.0, "w2": 0.45, "tau_c2_ms": 1500.0,
                 "tau_r2_ms": 2200.0}
        noisy(tr, of.predict(v, sim, truth), sigma=0.0)
        prob = of.Problem([tr], [sim])
        rng = np.random.default_rng(11)
        x, f, _ = of.optimise(v, prob, rng, n_rand=500, n_starts=4, nm_iter=500)
        got = of.unpack(v, x)
        for name, val in truth.items():
            self.assertLess(abs(got[name] / val - 1.0), 0.10, (name, got))
        self.assertLess(f, 0.02)

    def test_information_criterion_prefers_true_structure(self):
        """The memoryless single exponential is clearly worse than the K=2 truth."""
        tr = make_trace(probe_like_pieces())
        sim = of.Sim(tr, opto_params(2), -0.2)
        v2 = of.make_variant("opto", 2, False)
        truth = {"attack_ms": 14.0, "tau_r1_ms": 35.0, "w2": 0.45, "tau_c2_ms": 1500.0,
                 "tau_r2_ms": 2200.0}
        noisy(tr, of.predict(v2, sim, truth), sigma=0.03)
        prob = of.Problem([tr], [sim])
        rng = np.random.default_rng(2)
        v1 = of.make_variant("single")
        x1, f1, _ = of.optimise(v1, prob, rng, n_rand=200, n_starts=2, nm_iter=300)
        e2 = prob.rmse(v2, truth)
        self.assertGreater(f1, 3.0 * e2)
        n = int(tr.train_idx.size)
        bic1 = of.info_criteria(f1 ** 2, n, v1.n_params)["bic"]
        bic2 = of.info_criteria(e2 ** 2, n, v2.n_params)["bic"]
        self.assertLess(bic2, bic1)


def refined_params(k: int = 3, dose: float = 2.0, lvl: float = 3.0, hist: float = 2.0, mid: bool = True,
                   creep: float = 0.1, filters: bool = False) -> CompressorParams:
    p = opto_params(k, dose, filters)
    p.opto_level_k = lvl
    p.opto_hist_k = hist
    p.opto_hist_mid = mid
    p.opto_creep = creep
    return p


class RefinedAttackTests(unittest.TestCase):
    """Level / history attack, history on the middle branch and plateau creep (model.opto_step)."""

    def test_zero_is_bit_identical_to_v1(self):
        """Every addition at 0 (explicit zero tuple, default fields) reproduces the v1 recursion exactly."""
        from complens.model import opto_ext, opto_step, opto_coeffs
        x = sine_program([(0.15, -45.0), (0.5, -15.0), (0.3, -45.0), (0.2, -22.0), (0.3, -45.0)])
        p = opto_params(3, dose=3.0, filters=True)
        self.assertIsNone(opto_ext(p, SR))
        _, g_ref = UniversalCompressor(p, SR, 1).process(x[:, None], record_gr=True)
        m = UniversalCompressor(p, SR, 1)
        m.opto_ext = (max(p.attack_ms * 0.001 * SR, 1.0), 0.0, 0.0, False, 0.0)     # generic branch, all 0
        _, g_zero = m.process(x[:, None], record_gr=True)
        self.assertTrue(np.array_equal(g_ref, g_zero))
        w, ac, ar, tr0, dose, wref = opto_coeffs(p, SR)
        outs = []
        for ext in (None, (1.0, 0.0, 0.0, False, 0.0)):
            y = [0.0, 0.0, 0.0]
            outs.append([opto_step(y, t, w, ac, ar, tr0, dose, wref, ext) for t in (0.0, 8.0, 8.0, 3.0, 0.0, 0.0)])
        self.assertEqual(outs[0], outs[1])
        # fitter side: predict with all extras 0 is the v1 closed form
        tr = make_trace(probe_like_pieces())
        sim = of.Sim(tr, opto_params(3), -0.2)
        v = of.make_variant("opto", 3, True)
        d = {"attack_ms": 20.0, "tau_r1_ms": 30.0, "f2": 0.4, "tau_c2_ms": 150.0, "tau_r2_ms": 400.0,
             "f3": 0.15, "tau_c3_ms": 3000.0, "tau_r3_ms": 3000.0, "k_dose": 2.0}
        a = of.predict(v, sim, d)
        w3, tc, trr = of.opto_branches(v, d)
        b = of.predict_opto(sim, w3, tc, trr, 2.0, 0.0, 0.0, False, 0.0)
        self.assertTrue(np.array_equal(a, b))
        self.assertTrue(np.allclose(of.predict_opto_ext(sim, w3, tc, trr, 2.0), a, atol=1e-12))

    def test_refined_attack_math_vs_direct_loop(self):
        """Generic path equals a plain loop written from the documented equations (< 1e-9 dB);
        the fast path differs only by its look-up table."""
        p = refined_params()
        x = sine_program([(0.15, -45.0), (0.5, -15.0), (0.3, -45.0), (0.2, -22.0), (0.3, -45.0)])
        _, gr_fast = UniversalCompressor(p, SR, 1).process(x[:, None], record_gr=True)
        _, gr_gen = UniversalCompressor(p, SR, 1).process(x[:, None], sidechain=x[:, None], record_gr=True)
        w, tc, tr = p.opto_weights, [p.attack_ms] + p.opto_charge_ms[1:], p.opto_release_ms
        ta = p.attack_ms * 0.001 * SR
        ac = [1.0 - math.exp(-1.0 / (t * 0.001 * SR)) for t in tc]
        ar = [1.0 - math.exp(-1.0 / (t * 0.001 * SR)) for t in tr]
        pk = math.exp(-1.0 / (p.detector_release_ms * 0.001 * SR))
        y = [0.0, 0.0, 0.0]
        det = 0.0
        ref = np.empty(x.size)
        for i, v in enumerate(x):
            a = abs(v)
            det = a if a >= det else pk * det + (1.0 - pk) * a
            tgt = target_gr(20.0 * math.log10(max(det, 1e-9)), p)
            m = y[2] / max(w[2] * 10.0, 1e-6)
            ar0 = 1.0 - math.exp(-1.0 / (tr[0] * 0.001 * SR * (1.0 + p.opto_dose_k * m)))
            hist = 1.0 + p.opto_hist_k * m
            new = []
            for b in range(3):
                t = w[b] * tgt
                if b == 2:
                    t *= 1.0 + p.opto_creep
                if t > y[b]:
                    if b == 0:
                        f = hist * (1.0 + p.opto_level_k * (t - y[b]) / 10.0)
                        rate = 1.0 - math.exp(-f / ta)
                    elif b == 1:
                        rate = 1.0 - math.exp(math.log(1.0 - ac[1]) * hist)
                    else:
                        rate = ac[b]
                else:
                    rate = ar0 if b == 0 else ar[b]
                new.append(y[b] + (t - y[b]) * rate)
            y = new
            ref[i] = sum(y)
        self.assertLess(np.max(np.abs(gr_gen[:, 0] - ref)), 1e-9)
        self.assertLess(np.max(np.abs(gr_fast[:, 0] - ref)), 6e-3)
        # the additions act: the plain model charges slower at 12 dB of overshoot
        plain = opto_params(3, dose=2.0, filters=False)
        _, g0 = UniversalCompressor(plain, SR, 1).process(x[:, None], sidechain=x[:, None], record_gr=True)
        i5 = int(0.15 * SR) + int(0.005 * SR)
        self.assertGreater(gr_gen[i5, 0], 1.3 * g0[i5, 0])
        self.assertGreater(np.max(gr_gen), np.max(g0))                  # creep raises the plateau

    def test_refined_closed_form_matches_generic_loop(self):
        """Closed-form / scan evaluators (level, history, middle branch, creep) equal simulate_dynamics."""
        tr = make_trace(probe_like_pieces())
        static = opto_params(2)
        static.detector_release_ms = 1e-6
        sim = of.Sim(tr, static, 0.0)
        lv = np.repeat(tr.seg_level, tr.seg_n).tolist()
        rng = np.random.default_rng(9)
        for kw in (dict(lvl=True), dict(hist=True), dict(hist=True, mid=True), dict(creep=True),
                   dict(dose=True, lvl=True, hist=True, mid=True, creep=True)):
            for k in (2, 3):
                v = of.make_variant("opto", k, **kw)
                x = np.array(v.lo) + rng.random(len(v.lo)) * (np.array(v.hi) - np.array(v.lo))
                d = of.unpack(v, x)
                ref = simulate_dynamics(lv, of.to_params(v, d, static), 1000.0)
                got = of.predict(v, sim, d)
                self.assertLess(float(np.max(np.abs(ref - got))), 1e-9, v.name)

    def test_params_roundtrip_and_validation(self):
        v = of.make_variant("opto", 3, dose=True, lvl=True, hist=True, creep=True, mid=True)
        d = {"attack_ms": 20.0, "tau_r1_ms": 30.0, "f2": 0.4, "tau_c2_ms": 150.0, "tau_r2_ms": 400.0,
             "f3": 0.15, "tau_c3_ms": 3000.0, "tau_r3_ms": 3000.0, "k_dose": 2.0, "k_lvl": 1.5,
             "k_hist": 0.7, "c_creep": 0.05}
        p = of.to_params(v, d, opto_params(2))
        self.assertEqual((p.opto_level_k, p.opto_hist_k, p.opto_creep, p.opto_hist_mid), (1.5, 0.7, 0.05, True))
        v2 = of.variant_from_params(p)
        self.assertEqual(v2.name, v.name)
        d2 = of.params_dict(p)
        for kk, val in d.items():
            self.assertAlmostEqual(d2[kk], val, places=9)
        q = CompressorParams.from_dict(p.to_dict())
        self.assertEqual(q.opto_level_k, 1.5)
        bad = opto_params(2)
        bad.opto_hist_k = -1.0
        with self.assertRaises(ValueError):
            UniversalCompressor(bad, SR, 1)
        one = opto_params(2)
        one.opto_weights, one.opto_charge_ms, one.opto_release_ms = [1.0], [12.0], [30.0]
        one.opto_hist_k = 1.0
        with self.assertRaises(ValueError):
            UniversalCompressor(one, SR, 1)


class MainProbeTests(unittest.TestCase):
    # (seconds, carrier Hz, RMS dBFS or None)
    SPEC = [(0.3, 1000.0, None), (1.2, 1000.0, -8.0), (0.5, 1000.0, None), (0.05, 4000.0, -12.0),
            (0.3, 4000.0, None), (0.5, 4000.0, -12.0), (0.5, 4000.0, -30.0), (0.4, 1000.0, -16.0),
            (0.3, 1000.0, -45.0), (0.2, 160.0, -9.0), (0.3, 1000.0, None)]

    def _program(self):
        """Audio of a main-probe-like excerpt."""
        spec = self.SPEC
        parts, rows, n0 = [], [], 0
        for dur, f, lvl in spec:
            n = int(round(dur * SR))
            t = (np.arange(n) + n0) / SR
            amp = 0.0 if lvl is None else 10.0 ** (lvl / 20.0) * math.sqrt(2.0)
            parts.append(amp * np.sin(2.0 * np.pi * f * t))
            rows.append((n0, n))
            n0 += n
        return np.concatenate(parts), rows

    def test_target_series_and_segment_target(self):
        p = opto_params(3, filters=True)
        x, rows = self._program()
        # steady 1 kHz sine: target equals the static curve at (peak level + sine detector offset)
        a, n = rows[1]
        u = of.segment_target(p, x[a:a + n], SR)
        off = sine_detector_offset_db(p, SR)
        self.assertAlmostEqual(u, target_gr(-8.0 + CREST + off, p), delta=0.03)
        a, n = rows[2]
        self.assertEqual(of.segment_target(p, x[a:a + n], SR), 0.0)

    def _mt(self, p: CompressorParams, spec):
        """Lightweight MainTrace of the synthetic excerpt (targets through the model's own detector)."""
        x, rows = self._program()
        lut = of._target_lut(p)
        u = np.array([of.segment_target(p, x[a:a + n], SR, lut) for a, n in rows])
        i0 = np.array([a // 48 for a, _ in rows], dtype=np.int64)
        cnt = np.array([n // 48 for _, n in rows], dtype=np.int64)
        k = len(rows)
        groups = ["gap" if lv is None else "static" for _, _, lv in spec]
        mt = of.MainTrace(
            name="syn", t0_s=0.0, sr=SR, gr=np.zeros(int(i0[-1] + cnt[-1])), seg_i0=i0, seg_n=cnt, seg_u=u,
            seg_kind=groups, seg_group=groups, seg_carrier=np.array([f for _, f, _ in spec]),
            seg_level=np.array([of.SILENCE_DB if lv is None else lv for _, _, lv in spec]),
            seg_id=[f"s{i}" for i in range(k)], seg_start_s=i0 * 0.001, seg_dur_s=cnt * 0.001, g0={},
            analysis={}, manifest={})
        return x, mt

    def test_control_rate_vs_audio_rate_main_segments(self):
        """simulate_dynamics (1 ms, per-carrier detector offsets) vs the 48 kHz engine on main-probe-like
        segments (1 kHz steps, 4 kHz bursts and tails, a 160 Hz tone), level / history attack and creep on:
        < 0.1 dB RMS. The per-segment closed form (no detector release) is reported, it differs within
        ~15 ms after downward steps."""
        p = refined_params(3, dose=2.0, filters=True)
        x, mt = self._mt(p, self.SPEC)
        r = of.main_control_rate_rms(p, mt, x[:, None], SR, blocks=[(0, len(mt.seg_i0) - 1)])
        print(f"main-like control-rate vs audio-rate RMS {r['rms_db']:.4f} dB (max {r['max_db']:.3f}); "
              f"closed form {r['closed_form_rms_db']:.4f} dB (max {r['closed_form_max_db']:.3f})")
        self.assertLess(r["rms_db"], 0.1)
        self.assertLess(r["closed_form_rms_db"], 0.35)
        pl = opto_params(3, dose=2.0, filters=True)
        rp = of.main_control_rate_rms(pl, mt, x[:, None], SR, blocks=[(0, len(mt.seg_i0) - 1)])
        self.assertLess(rp["rms_db"], 0.1)

    def test_main_objective_zero_at_truth(self):
        """Joint objective with a main-probe term is 0 at the generating parameters and grows away."""
        p = opto_params(3, filters=True)
        x, mt = self._mt(p, self.SPEC)
        groups = ["gap", "static", "gap", "attack", "gap", "rel_burst", "rel_tail", "knee", "dist", "sc", "gap"]
        mt.seg_group = groups
        i0, cnt, u = mt.seg_i0, mt.seg_n, mt.seg_u
        sim = of.Sim(None, None, 0.0, 1e-12, i0=i0, cnt=cnt, u=u, n=mt.n)
        v = of.make_variant("opto", 3, dose=True, lvl=True, hist=True, creep=True)
        truth = {"attack_ms": 20.0, "tau_r1_ms": 30.0, "f2": 0.4, "tau_c2_ms": 150.0, "tau_r2_ms": 400.0,
                 "f3": 0.15, "tau_c3_ms": 3000.0, "tau_r3_ms": 3000.0, "k_dose": 2.0, "k_lvl": 1.5,
                 "k_hist": 0.7, "c_creep": 0.05}
        mt.gr = of.predict(v, sim, truth)
        of._main_masks(mt)
        md = of.MainData(mt, 1e-12)
        self.assertGreater(md.pa.size, 3)
        tr = make_trace(probe_like_pieces())
        tr.gr = np.zeros(tr.n)
        prob = of.Problem([tr], [of.Sim(tr, opto_params(3), 0.0)], mains=[md], w_main=1.0, w_pt=1.0)
        base = of.Problem([tr], [of.Sim(tr, opto_params(3), 0.0)])
        vdyn = base.rmse(v, truth)
        self.assertAlmostEqual(prob.rmse(v, truth), vdyn, places=9)          # main terms are 0 at truth
        self.assertGreater(prob.rmse(v, dict(truth, k_lvl=0.01)), vdyn + 0.01)
        ev = of.evaluate_main(of.predict(v, sim, truth), md)
        self.assertLess(ev["plateau_rmse_db"], 1e-9)
        self.assertEqual(len(ev["attack_bursts"]), 1)


class OptoMaxCombinerTests(unittest.TestCase):
    """opto_combine "max": GR is the largest branch state (default "sum" is untouched)."""

    TRUTH = {"attack_ms": 14.0, "tau_r1_ms": 35.0, "w1": 0.8, "tau_c2_ms": 1500.0, "tau_r2_ms": 2200.0,
             "w2": 0.9}

    def test_default_is_sum_and_invalid_raises(self):
        self.assertEqual(CompressorParams().opto_combine, "sum")
        self.assertEqual(CompressorParams.from_dict({"release_mode": "dual"}).opto_combine, "sum")
        p = opto_params(2)
        p.opto_combine = "min"
        with self.assertRaises(ValueError):
            UniversalCompressor(p, SR, 1)

    def test_max_differs_from_sum_and_is_bounded_by_it(self):
        x = sine_program([(0.2, -45.0), (1.0, -15.0), (1.0, -45.0)])
        p = opto_params(2, filters=False)
        _, g_sum = UniversalCompressor(p, SR, 1).process(x[:, None], record_gr=True)
        q = opto_params(2, filters=False)
        q.opto_combine = "max"
        _, g_max = UniversalCompressor(q, SR, 1).process(x[:, None], record_gr=True)
        self.assertTrue(np.all(g_max <= g_sum + 1e-12))
        self.assertGreater(float(np.max(g_sum - g_max)), 1.0)
        # one branch at weight 1: max equals that single branch
        r = opto_params(2, filters=False)
        r.opto_weights = [1.0, 1.0]
        r.opto_combine = "max"
        r.opto_charge_ms = [12.0, 12.0]
        r.opto_release_ms = [30.0, 30.0]
        s1 = opto_params(2, filters=False)
        s1.opto_weights = [1.0, 0.0]
        s1.opto_charge_ms = [12.0, 12.0]
        s1.opto_release_ms = [30.0, 30.0]
        _, ga = UniversalCompressor(r, SR, 1).process(x[:, None], record_gr=True)
        _, gb = UniversalCompressor(s1, SR, 1).process(x[:, None], record_gr=True)
        self.assertLess(float(np.max(np.abs(ga - gb))), 1e-12)

    def test_closed_form_matches_generic_loop(self):
        tr = make_trace(probe_like_pieces())
        static = opto_params(2)
        static.detector_release_ms = 1e-6
        sim = of.Sim(tr, static, 0.0)
        lv = np.repeat(tr.seg_level, tr.seg_n).tolist()
        for dose in (False, True):
            v = of.make_variant("opto_max", 2, dose)
            d = dict(self.TRUTH, k_dose=3.0) if dose else dict(self.TRUTH)
            p = of.to_params(v, d, static)
            self.assertEqual(p.opto_combine, "max")
            ref = simulate_dynamics(lv, p, 1000.0)
            got = of.predict(v, sim, d)
            self.assertLess(float(np.max(np.abs(ref - got))), 1e-9, v.name)
            self.assertGreater(float(np.max(got)), 2.0)
            dd = of.params_dict(p)
            for key in d:
                self.assertAlmostEqual(dd[key], d[key], places=9)
            self.assertTrue(of.variant_from_params(p).maxc)

    def test_sum_variants_unchanged(self):
        """The default (sum) predictions do not depend on the new combiner argument."""
        tr = make_trace(probe_like_pieces())
        sim = of.Sim(tr, opto_params(2), 0.0)
        w, tc, tr_ = [0.55, 0.45], [14.0, 1500.0], [35.0, 2200.0]
        a = of.predict_opto(sim, w, tc, tr_, 2.0)
        b = of.predict_opto(sim, w, tc, tr_, 2.0, combine_max=False)
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(of.make_variant("opto", 2, True).maxc)


class OptoLinearReleaseTests(unittest.TestCase):
    """opto_lin_db_s: the slowest branch also releases linearly in dB (default 0 = unchanged)."""

    TRUTH = {"attack_ms": 14.0, "tau_r1_ms": 35.0, "w2": 0.45, "tau_c2_ms": 1500.0, "tau_r2_ms": 2200.0,
             "r_lin_db_s": 1.5}

    def test_default_off_and_validation(self):
        self.assertEqual(CompressorParams().opto_lin_db_s, 0.0)
        p = opto_params(2)
        p.opto_lin_db_s = -1.0
        with self.assertRaises(ValueError):
            UniversalCompressor(p, SR, 1)
        x = sine_program([(0.2, -45.0), (1.0, -15.0), (1.5, -45.0)])
        _, a = UniversalCompressor(opto_params(2, filters=False), SR, 1).process(x[:, None], record_gr=True)
        q = opto_params(2, filters=False)
        q.opto_lin_db_s = 0.0
        _, b = UniversalCompressor(q, SR, 1).process(x[:, None], record_gr=True)
        self.assertTrue(np.array_equal(a, b))

    def test_linear_term_releases_faster_and_is_bounded(self):
        x = sine_program([(0.2, -45.0), (3.0, -15.0), (3.0, -45.0)])
        p = opto_params(2, filters=False)
        _, g0 = UniversalCompressor(p, SR, 1).process(x[:, None], record_gr=True)
        q = opto_params(2, filters=False)
        q.opto_lin_db_s = 2.0
        _, g1 = UniversalCompressor(q, SR, 1).process(x[:, None], record_gr=True)
        self.assertTrue(np.all(g1 >= -1e-12))
        n_end = int(3.2 * SR)
        self.assertLess(float(g1[n_end + 2 * SR, 0]), float(g0[n_end + 2 * SR, 0]) - 0.5)

    def test_closed_form_matches_generic_loop(self):
        tr = make_trace(probe_like_pieces())
        static = opto_params(2)
        static.detector_release_ms = 1e-6
        sim = of.Sim(tr, static, 0.0)
        lv = np.repeat(tr.seg_level, tr.seg_n).tolist()
        for kw, extra in (({"dose": False}, {}), ({"dose": True}, {"k_dose": 3.0}),
                          ({"dose": True, "hist": True, "lvl": True}, {"k_dose": 3.0, "k_hist": 2.0, "k_lvl": 1.5})):
            v = of.make_variant("opto", 2, lin=True, **kw)
            d = dict(self.TRUTH, **extra)
            p = of.to_params(v, d, static)
            self.assertEqual(p.opto_lin_db_s, 1.5)
            ref = simulate_dynamics(lv, p, 1000.0)
            got = of.predict(v, sim, d)
            self.assertLess(float(np.max(np.abs(ref - got))), 1e-9, v.name)
            dd = of.params_dict(p)
            self.assertAlmostEqual(dd["r_lin_db_s"], 1.5, places=9)
            self.assertTrue(of.variant_from_params(p).lin)
        v0 = of.make_variant("opto", 2, True)
        d0 = {k: val for k, val in self.TRUTH.items() if k != "r_lin_db_s"}
        d0["k_dose"] = 3.0
        self.assertFalse(v0.lin)
        a = of.predict(v0, sim, d0)
        b = of.predict(of.make_variant("opto", 2, True, lin=True), sim, dict(d0, r_lin_db_s=1e-9))
        self.assertLess(float(np.max(np.abs(a - b))), 1e-6)


class OutputNameAndRestTests(unittest.TestCase):
    def test_model_name_option(self):
        import tempfile
        from pathlib import Path
        from unittest import mock
        with tempfile.TemporaryDirectory() as td, mock.patch.object(of, "format_report", return_value="x"):
            of.write_outputs({}, td, CompressorParams())
            of.write_outputs({}, Path(td) / "b", CompressorParams(), "ssl")
            self.assertTrue((Path(td) / "model_la2a_opto.json").exists())
            self.assertTrue((Path(td) / "opto_fit.md").exists())
            self.assertTrue((Path(td) / "b" / "model_ssl_opto.json").exists())
            self.assertFalse((Path(td) / "b" / "model_la2a_opto.json").exists())

    def test_rest_offset_from_short_burst_tails(self):
        """Median of the last 3 s of tails after short bursts; long-burst tails are ignored."""
        P = -45.0
        pieces = [(1.0, -20.0, "reference_tone", "initial"), (6.0, P, "initial_rest", "initial")]
        for dur in (0.05, 0.2, 0.05, 2.0):
            pieces += [(dur, -18.0, "ref_burst" if dur == 0.05 else "burst", "matrix"),
                       (15.0, P, "ref_tail" if dur == 0.05 else "tail", "matrix")]
        tr = make_trace(pieces)
        tr.gr[:] = 0.0
        for k, kind in enumerate(tr.seg_kind):
            if kind in ("ref_tail", "tail"):
                a, m = int(tr.seg_i0[k]), int(tr.seg_n[k])
                tr.gr[a + m - 3000:a + m] = -1.2 if tr.seg_n[k - 1] < 300 else -0.4
        r = of.estimate_rest_offset_db(tr)
        self.assertAlmostEqual(r["offset_db"], -1.2, places=9)
        self.assertEqual(r["n_tails"], 3)


if __name__ == "__main__":
    unittest.main()
