"""Revision 9, Analogue Stereo: the component-tolerance L/R variant (complens/analog_stereo.py,
model.py, node format version 5, profiles / exports, C++ core parity)."""

import dataclasses
import json
import math
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "cpp_parity"))

from complens import node_format as nf
from complens.analog_stereo import apply_variant, make_offsets, neutral_offsets
from complens.export import generate_cpp_header, generate_network_xml, generate_snex_header
from complens.model import (ANALOG_NEUTRAL, ANALOG_TERMS, CompressorParams, UniversalCompressor,
                            analog_scaled_params, load_params, save_params)
from complens.profiles import get_profile, profile_names

SR = 48000
CORE_HEADER = REPO / "hise" / "ThirdParty" / "src" / "CompLensCore.h"
COMP_HEADER = REPO / "hise" / "ThirdParty" / "CompLensComp.h"
LOADER = REPO / "hise" / "Scripts" / "complens_loader.js"
DOC = ROOT / "docs" / "HISE_INTEGRATION.md"
BUS_MODEL = REPO / "validation_runs" / "bus_auto" / "analysis" / "model.json"

THR = -30.0
DB = 20.0 / math.log(10.0)


def static_model(**kw) -> CompressorParams:
    """Hard knee, ratio 4, threshold -30 dB, no measured curve and no sidechain filter:
    GR = 0.75 * (level_db + 30) above the threshold, slow GR smoothing (steady under a sine)."""
    base = dict(threshold_db=THR, ratio=4.0, knee_db=0.0, knee_shape="hard", curve=[],
                detector="peak", detector_release_ms=50.0, attack_ms=50.0, release_ms=500.0,
                release_mode="single", makeup_db=0.0, mix=1.0, sidechain_filters=[])
    base.update(kw)
    return CompressorParams(**base)


def with_offsets(model: CompressorParams, left=None, right=None, on: bool = True) -> CompressorParams:
    """``model`` with explicit offsets: neutral except the given terms (dicts)."""
    def full(d):
        out = dict(ANALOG_NEUTRAL)
        out.update(d or {})
        return out
    return dataclasses.replace(model, analog_stereo=on,
                               analog_offsets={"L": full(left), "R": full(right)})


def sine(freq: float, amp: float, seconds: float, sr: int = SR) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return amp * np.sin(2.0 * np.pi * freq * t)


def render(p: CompressorParams, x: np.ndarray, sr: int = SR, sidechain: bool = False):
    u = UniversalCompressor(p, sr, x.shape[1] if x.ndim > 1 else 1)
    return u.process(x, sidechain=(x if sidechain else None), record_gr=True)


def stereo_program(seconds: float = 0.6) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    env = np.linspace(0.05, 0.9, len(t))
    return np.stack([np.sin(2 * np.pi * 1000 * t) * env, 0.3 * np.sin(2 * np.pi * 1300 * t + 0.4)
                     * env[::-1]], axis=1)


def tone2(level_db: float = -10.0, seconds: float = 1.5) -> np.ndarray:
    """The same 1 kHz sine in both channels."""
    s = sine(1000.0, 10.0 ** (level_db / 20.0), seconds)
    return np.stack([s, s], axis=1)


def steady(gr: np.ndarray, frac: float = 0.8) -> np.ndarray:
    return np.mean(gr[int(frac * len(gr)):], axis=0)


def opto_model(**kw) -> CompressorParams:
    base = dict(release_mode="opto", opto_weights=[0.55, 0.3, 0.15], opto_charge_ms=[20.0, 100.0, 600.0],
                opto_release_ms=[60.0, 400.0, 2500.0], attack_ms=20.0)
    base.update(kw)
    return static_model(**base)


def mode_models() -> dict:
    return {
        "single": static_model(attack_ms=20.0, release_ms=150.0, hold_ms=60.0),
        "single + linear release": static_model(attack_ms=20.0, release_ms=150.0, release_lin_db_s=30.0),
        "opto": opto_model(),
        "auto": static_model(attack_ms=20.0, release_mode="auto", release_fast_ms=40.0,
                             release_slow_ms=900.0, release_memory_ms=700.0, release_auto_depth=0.8,
                             release_auto_curve=1.2),
        "dual": static_model(attack_ms=20.0, release_mode="dual", release_fast_ms=40.0,
                             release_slow_ms=800.0, release_fast_fraction=0.5, hold_ms=40.0),
        "program": static_model(attack_ms=20.0, release_ms=300.0, release_mode="program",
                                release_taus_ms=[[0.0, 500.0], [6.0, 300.0], [15.0, 120.0]]),
    }


# ---------------------------------------------------------------------------
# make_offsets / apply_variant
# ---------------------------------------------------------------------------

class OffsetTests(unittest.TestCase):
    def test_deterministic_per_seed(self):
        m = CompressorParams()
        a, b = make_offsets(m, 0.05, 11), make_offsets(m, 0.05, 11)
        self.assertEqual(a, b)
        self.assertNotEqual(a, make_offsets(m, 0.05, 12))
        self.assertEqual(set(a), {"L", "R"})
        self.assertEqual(tuple(a["L"]), ANALOG_TERMS)
        self.assertEqual(tuple(a["R"]), ANALOG_TERMS)
        self.assertEqual(ANALOG_TERMS, ("threshold_db", "gr_scale", "gain_db", "attack_scale",
                                        "release_scale", "detector_scale", "gr_dist_scale",
                                        "drive_scale", "hyst_scale"))

    def test_worst_case_and_sigma_over_2000_seeds(self):
        t = 0.05
        # worst case of D (dB for the level terms, the log ratio for the scale terms)
        bound = {"threshold_db": DB * 2 * t, "gr_scale": 2 * t + 0.008, "gain_db": 0.5 * DB * 2 * t,
                 "attack_scale": 2 * t, "release_scale": 2 * t, "detector_scale": 2 * t,
                 "gr_dist_scale": 4 * t, "drive_scale": t, "hyst_scale": 2 * t}
        opto_bound = dict(bound, gr_scale=4 * t, attack_scale=4 * t, release_scale=4 * t)
        for model, bd in ((CompressorParams(), bound), (opto_model(), opto_bound)):
            seen = {k: [] for k in ANALOG_TERMS}
            for seed in range(2000):
                o = make_offsets(model, t, seed)
                for k in ANALOG_TERMS:
                    d = (o["L"][k] - o["R"][k]) if k in ("threshold_db", "gain_db") \
                        else math.log(o["L"][k]) - math.log(o["R"][k])
                    seen[k].append(d)
            for k in ANALOG_TERMS:
                worst = float(np.max(np.abs(seen[k])))
                self.assertLessEqual(worst, bd[k] * (1.0 + 1e-9), k)
                self.assertGreater(worst, 0.5 * bd[k], k)        # the range is really used
            sd = float(np.std(seen["threshold_db"]))
            self.assertTrue(0.28 < sd < 0.33, sd)                # sigma 0.31 dB (0.29 after the clipping)

    def test_mirroring_and_zero_tolerance(self):
        for seed in range(50):
            o = make_offsets(CompressorParams(), 0.05, seed)
            for k in ANALOG_TERMS:
                if k in ("threshold_db", "gain_db"):
                    self.assertEqual(o["L"][k] + o["R"][k], 0.0, k)          # means 0
                else:
                    self.assertAlmostEqual(o["L"][k] * o["R"][k], 1.0, places=12, msg=k)   # means 1
                    self.assertGreater(o["L"][k], 0.0)
        z = make_offsets(CompressorParams(), 0.0, 5)
        for side in ("L", "R"):
            self.assertEqual(z[side], ANALOG_NEUTRAL)
        self.assertEqual(z, neutral_offsets())

    def test_the_stream_does_not_depend_on_the_model(self):
        plain, opto = CompressorParams(), opto_model()
        a, b = make_offsets(plain, 0.05, 3), make_offsets(opto, 0.05, 3)
        for k in ("threshold_db", "gain_db", "detector_scale", "gr_dist_scale", "drive_scale",
                  "hyst_scale"):
            self.assertEqual(a["L"][k], b["L"][k], k)
        for k in ("gr_scale", "attack_scale", "release_scale"):
            self.assertNotEqual(a["L"][k], b["L"][k], k)             # the opto gain element
        # with 2 * (p8 + p9) the opto timing spread is exactly twice the plain one (log domain)
        for k in ("attack_scale", "release_scale"):
            self.assertAlmostEqual(math.log(b["L"][k]), 2.0 * math.log(a["L"][k]), places=12)

    def test_apply_variant(self):
        m = CompressorParams(analog_stereo=True)
        v = apply_variant(m, 0.03, 9)
        self.assertEqual((v.analog_tolerance, v.analog_seed, v.analog_stereo), (0.03, 9, True))
        self.assertEqual(v.analog_offsets, make_offsets(m, 0.03, 9))
        self.assertEqual(m.analog_offsets, {})                      # the model is not modified
        self.assertFalse(apply_variant(CompressorParams(), 0.05, 1).analog_stereo)
        self.assertEqual(apply_variant(m, 0.0, 9).analog_offsets, {})   # tolerance 0 = no variant

    def test_bad_arguments(self):
        m = CompressorParams()
        for t in (-0.01, 0.06, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                make_offsets(m, t, 1)
        for s in (-1, 1.5, True, "3"):
            with self.assertRaises(ValueError):
                make_offsets(m, 0.05, s)

    def test_model_fields_round_trip_and_old_json_loads(self):
        v = apply_variant(static_model(analog_stereo=True), 0.04, 21)
        d = v.to_dict()
        self.assertEqual(CompressorParams.from_dict(json.loads(json.dumps(d))), v)
        with tempfile.TemporaryDirectory() as td:
            save_params(v, Path(td) / "m.json")
            self.assertEqual(load_params(Path(td) / "m.json"), v)
        old = json.loads(BUS_MODEL.read_text(encoding="utf-8"))
        for k in ("analog_stereo", "analog_tolerance", "analog_seed", "analog_offsets"):
            old.pop(k, None)
        m = CompressorParams.from_dict(old)
        self.assertEqual((m.analog_stereo, m.analog_tolerance, m.analog_seed, m.analog_offsets),
                         (False, 0.0, 0, {}))

    def test_offsets_are_validated(self):
        good = neutral_offsets()
        CompressorParams(analog_offsets=good)
        for bad in ({"L": dict(ANALOG_NEUTRAL)},
                    {"L": dict(ANALOG_NEUTRAL), "R": {"nope": 1.0}},
                    {"L": dict(ANALOG_NEUTRAL), "R": dict(ANALOG_NEUTRAL, attack_scale=0.0)},
                    {"L": dict(ANALOG_NEUTRAL), "R": dict(ANALOG_NEUTRAL, threshold_db=float("nan"))},
                    []):
            with self.assertRaises(ValueError):
                CompressorParams(analog_offsets=bad)


# ---------------------------------------------------------------------------
# bit-identity: switch off, no offsets, neutral offsets, mono, extra channels
# ---------------------------------------------------------------------------

def identity_models() -> dict:
    m = mode_models()
    m["full"] = static_model(hysteresis_db=2.0, hysteresis_fitted=True, gr_dist_enabled=True,
                             gr_dist_k2=[2e-3, 1e-4], gr_dist_k3=[-4e-3, 2e-4], output_stage="tanh",
                             output_drive=2.0, detector="rms", rms_window_ms=20.0, auto_makeup=0.2,
                             makeup_db=2.0, attack_ms=10.0, release_ms=100.0)
    return m


class IdentityTests(unittest.TestCase):
    def test_switch_off_with_offsets_is_the_plain_model(self):
        x = stereo_program()
        for name, p in identity_models().items():
            v = dataclasses.replace(apply_variant(p, 0.05, 4), analog_stereo=False)
            for sc in (False, True):               # the LUT fast path and the generic loop
                y0, g0 = render(p, x, sidechain=sc)
                y1, g1 = render(v, x, sidechain=sc)
                np.testing.assert_array_equal(y0, y1, name)
                np.testing.assert_array_equal(g0, g1, name)

    def test_neutral_offsets_with_the_switch_on_are_the_plain_model(self):
        # the per-channel coefficient sets, gain cell and gain computer reproduce the shared ones
        x = stereo_program()
        for name, p in identity_models().items():
            v = with_offsets(p)
            for sc in (False, True):
                y0, g0 = render(p, x, sidechain=sc)
                y1, g1 = render(v, x, sidechain=sc)
                np.testing.assert_array_equal(y0, y1, name)
                np.testing.assert_array_equal(g0, g1, name)

    def test_mono_ignores_the_offsets(self):
        x = stereo_program()[:, :1]
        for name, p in identity_models().items():
            v = apply_variant(dataclasses.replace(p, analog_stereo=True), 0.05, 4)
            self.assertTrue(UniversalCompressor(v, SR, 1)._an_cfg is None)
            for sc in (False, True):
                y0, g0 = render(p, x, sidechain=sc)
                y1, g1 = render(v, x, sidechain=sc)
                np.testing.assert_array_equal(y0, y1, name)
                np.testing.assert_array_equal(g0, g1, name)

    def test_channels_beyond_two_use_no_offsets(self):
        s = stereo_program(0.3)
        x = np.stack([s[:, 0], s[:, 1], 0.5 * s[:, 0]], axis=1)
        p = static_model(stereo_link="independent", attack_ms=5.0, release_ms=80.0)
        v = apply_variant(dataclasses.replace(p, analog_stereo=True), 0.05, 4)
        y0, g0 = render(p, x)
        y1, g1 = render(v, x)
        np.testing.assert_array_equal(y0[:, 2], y1[:, 2])
        np.testing.assert_array_equal(g0[:, 2], g1[:, 2])
        self.assertGreater(float(np.max(np.abs(g0[:, :2] - g1[:, :2]))), 1e-3)   # L and R do change

    def test_runtime_switch(self):
        x = stereo_program()
        p = apply_variant(static_model(attack_ms=5.0, release_ms=80.0), 0.05, 6)
        self.assertFalse(UniversalCompressor(p, SR, 2).analog_stereo_on)
        u = UniversalCompressor(p, SR, 2)
        u.set_analog_stereo(True)
        self.assertTrue(u.analog_stereo_on and u.analog_active())
        y_on, g_on = u.process(x, record_gr=True)
        on = UniversalCompressor(dataclasses.replace(p, analog_stereo=True), SR, 2)
        np.testing.assert_array_equal(on.process(x, record_gr=True)[1], g_on)
        u.set_analog_stereo(False)
        self.assertFalse(u.analog_active())
        u.reset()
        y_off, g_off = u.process(x, record_gr=True)
        np.testing.assert_array_equal(render(dataclasses.replace(p, analog_offsets={}), x)[1], g_off)
        self.assertFalse(np.array_equal(g_on, g_off))
        # set_params follows the model's switch default
        u.set_params(dataclasses.replace(p, analog_stereo=True))
        self.assertTrue(u.analog_stereo_on)


# ---------------------------------------------------------------------------
# each term
# ---------------------------------------------------------------------------

def crossing(gr: np.ndarray, level: float, start: int, rising: bool) -> int:
    seg = gr[start:]
    idx = np.nonzero(seg >= level)[0] if rising else np.nonzero(seg <= level)[0]
    return int(idx[0]) if len(idx) else -1


class TermTests(unittest.TestCase):
    def test_threshold_shifts_the_static_gr_by_offset_times_slope(self):
        slope = 1.0 - 1.0 / 4.0
        x = tone2(-10.0)
        base = render(static_model(), x)[1]
        for oL, oR in ((0.8, -0.8), (0.4, 0.0), (-0.5, 0.3)):
            g = steady(render(with_offsets(static_model(), {"threshold_db": oL}, {"threshold_db": oR}), x)[1])
            g0 = steady(base)
            self.assertAlmostEqual(g[0] - g0[0], slope * oL, delta=0.01)
            self.assertAlmostEqual(g[1] - g0[1], slope * oR, delta=0.01)
            self.assertAlmostEqual(g[0] - g[1], slope * (oL - oR), delta=0.01)

    def test_threshold_is_added_after_the_link_and_the_hysteresis(self):
        # a threshold offset equals the opposite shift of the model threshold, in every link mode
        x = stereo_program(0.5)
        for link in ("max", "mean", "sum", "independent"):
            m = static_model(stereo_link=link, hysteresis_db=2.0, hysteresis_fitted=True,
                             attack_ms=5.0, release_ms=60.0)
            v = with_offsets(m, {"threshold_db": 1.5}, {"threshold_db": -0.5})
            gv = render(v, x, sidechain=True)[1]
            for c, o in ((0, 1.5), (1, -0.5)):
                ref = render(dataclasses.replace(m, threshold_db=THR - o), x, sidechain=True)[1][:, c]
                np.testing.assert_allclose(gv[:, c], ref, atol=1e-9, err_msg=f"{link} ch{c}")

    def test_gr_scale_scales_the_gr(self):
        x = tone2(-10.0)
        g0 = steady(render(static_model(), x)[1])[0]
        y, g = render(with_offsets(static_model(), {"gr_scale": 1.2}, {"gr_scale": 0.9}), x)
        gs = steady(g)
        self.assertAlmostEqual(gs[0], 1.2 * g0, delta=1e-9 * g0 + 1e-9)
        self.assertAlmostEqual(gs[1], 0.9 * g0, delta=1e-9 * g0 + 1e-9)
        # the gain cell applies the scaled GR
        n = len(x)
        out_db = 20 * np.log10(np.sqrt(np.mean(y[int(0.8 * n):] ** 2, axis=0)) / np.sqrt(np.mean(x[int(0.8 * n):, 0] ** 2)))
        np.testing.assert_allclose(out_db, [-gs[0], -gs[1]], atol=0.05)
        # also in the generic loop
        gs2 = steady(render(with_offsets(static_model(), {"gr_scale": 1.2}, {"gr_scale": 0.9}), x, sidechain=True)[1])
        np.testing.assert_allclose(gs2, gs, atol=0.02)

    def test_attack_scale_and_release_scale_change_the_time_constants(self):
        sr = 8000
        sL, sR = 1.25, 0.8
        ratio = sL / sR
        burst, tail = 12.0, 8.0
        n1, n2 = int(burst * sr), int(tail * sr)
        amp = 10.0 ** (-10.0 / 20.0)
        dc = np.concatenate([np.full(n1, amp), np.zeros(n2)])
        x = np.stack([dc, dc], axis=1)
        for name, base in mode_models().items():
            base = dataclasses.replace(base, detector_release_ms=0.01)
            rel_only = name == "single + linear release"
            res = {}
            for term in ("attack_scale", "release_scale"):
                v = with_offsets(base, {term: sL}, {term: sR})
                g = render(v, x, sr=sr)[1]
                g0 = g[n1 - 1]
                tgt = 15.0
                # fixed crossing levels: 30 % of the target (attack), half of the settled GR (release)
                ta = [crossing(g[:n1, c], 0.3 * tgt, 0, True) for c in (0, 1)]
                tr = [crossing(g[:, c], 0.5 * g0[c], n1, False) for c in (0, 1)]
                self.assertTrue(min(ta) > 0 and min(tr) > 0, (name, term, ta, tr))
                res[term] = (ta[0] / ta[1], tr[0] / tr[1])
            tol = 0.02 * ratio
            if not rel_only:
                self.assertAlmostEqual(res["attack_scale"][0], ratio, delta=tol, msg=f"{name} attack")
            self.assertAlmostEqual(res["attack_scale"][1], 1.0, delta=0.02, msg=f"{name} release/attack")
            self.assertAlmostEqual(res["release_scale"][1], ratio, delta=tol, msg=f"{name} release")
            self.assertAlmostEqual(res["release_scale"][0], 1.0, delta=0.02, msg=f"{name} attack/release")

    def test_detector_scale_scales_the_detector_times(self):
        sr = 8000
        sL, sR = 1.25, 0.8
        ratio = sL / sR
        amp = 10.0 ** (-10.0 / 20.0)
        # RMS window: rising step
        n1 = int(3.0 * sr)
        x = np.concatenate([np.zeros(sr // 10), np.full(n1, amp)])
        x = np.stack([x, x], axis=1)
        # the detectors act before the link, so the channels are compared with the independent link
        m = static_model(detector="rms", rms_window_ms=200.0, attack_ms=0.1, release_ms=0.1,
                         stereo_link="independent")
        g = render(with_offsets(m, {"detector_scale": sL}, {"detector_scale": sR}), x, sr=sr)[1]
        tl, tr_ = crossing(g[:, 0], 7.5, 0, True), crossing(g[:, 1], 7.5, 0, True)
        self.assertTrue(tl > 0 and tr_ > 0, (tl, tr_))
        self.assertAlmostEqual((tl - sr // 10) / (tr_ - sr // 10), ratio, delta=0.03 * ratio)
        # peak detector release: falling step
        n1 = int(2.0 * sr)
        x = np.concatenate([np.full(n1, amp), np.zeros(int(2.0 * sr))])
        x = np.stack([x, x], axis=1)
        m = static_model(detector_release_ms=200.0, attack_ms=0.1, release_ms=0.1, stereo_link="independent")
        g = render(with_offsets(m, {"detector_scale": sL}, {"detector_scale": sR}), x, sr=sr)[1]
        tl = crossing(g[:, 0], 7.5, n1, False)
        tr_ = crossing(g[:, 1], 7.5, n1, False)
        self.assertTrue(tl > 0 and tr_ > 0)
        self.assertAlmostEqual(tl / tr_, ratio, delta=0.03 * ratio)

    def test_gain_db_offsets_the_output_level(self):
        for thr in (0.0, THR):          # without and with gain reduction
            x = tone2(-12.0)
            y, g = render(with_offsets(static_model(threshold_db=thr), {"gain_db": 0.7}, {"gain_db": -0.3}), x)
            np.testing.assert_array_equal(g[:, 0], g[:, 1])              # the GR is not touched
            n = len(x)
            rms = np.sqrt(np.mean(y[int(0.8 * n):] ** 2, axis=0))
            self.assertAlmostEqual(20 * math.log10(rms[0] / rms[1]), 1.0, places=6)

    def test_gr_dist_scale_scales_the_harmonics(self):
        m = static_model(gr_dist_enabled=True, gr_dist_k2=[2e-3, 1e-4], gr_dist_k3=[0.0, 0.0])
        x = tone2(-10.0, 1.5)
        y, _ = render(with_offsets(m, {"gr_dist_scale": 1.25}, {"gr_dist_scale": 0.8}), x)
        seg = y[SR:SR + 24000]                                           # 500 whole cycles
        spec = np.abs(np.fft.rfft(seg, axis=0)) / len(seg) * 2
        h2 = spec[1000, :]                                               # bin of 2 kHz (0.5 s window)
        self.assertGreater(h2[1], 2e-5)
        self.assertAlmostEqual(h2[0] / h2[1], 1.25 / 0.8, delta=0.01 * 1.5625)

    def test_drive_scale_scales_the_output_drive(self):
        m = static_model(output_stage="tanh", output_drive=2.0, threshold_db=0.0)
        x = tone2(-3.0, 0.5)
        y, _ = render(with_offsets(m, {"drive_scale": 1.5}, {"drive_scale": 0.5}), x)
        for c, s in ((0, 1.5), (1, 0.5)):
            ref, _ = render(dataclasses.replace(m, output_drive=2.0 * s), x[:, :1])
            np.testing.assert_array_equal(y[:, c], ref[:, 0])
        self.assertGreater(float(np.max(np.abs(y[:, 0] - y[:, 1]))), 1e-3)

    def test_hyst_scale_scales_the_loop_width(self):
        sL, sR = 1.25, 0.8
        h = 4.0
        up = np.arange(-36.0, -11.0, 2.0)
        levels = np.concatenate([up, up[-2::-1]])
        dwell = 0.25
        s = np.concatenate([sine(1000.0, 10.0 ** (lv / 20.0), dwell) for lv in levels])
        x = np.stack([s, s], axis=1)
        m = static_model(hysteresis_db=h, hysteresis_fitted=True, attack_ms=2.0, release_ms=20.0,
                         detector_release_ms=20.0)
        gr = render(with_offsets(m, {"hyst_scale": sL}, {"hyst_scale": sR}), x)[1]
        n = int(dwell * SR)
        g = np.array([np.mean(gr[k * n + int(0.8 * n):(k + 1) * n], axis=0) for k in range(len(levels))])
        k = len(up)
        widths = []
        for c in (0, 1):
            l_up = float(np.interp(6.0, g[:k, c], up))
            l_dn = float(np.interp(6.0, g[k - 1:, c][::-1], up))
            widths.append(l_up - l_dn)
        self.assertAlmostEqual(widths[0], h * sL, delta=0.05 * h * sL)
        self.assertAlmostEqual(widths[1], h * sR, delta=0.05 * h * sR)

    def test_linked_modes_give_different_channels_only_when_on(self):
        x = tone2(-10.0, 0.8)
        for link in ("max", "mean", "sum", "independent"):
            m = apply_variant(static_model(stereo_link=link, attack_ms=5.0, release_ms=50.0), 0.05, 7)
            for sc in (False, True):
                g_off = render(m, x, sidechain=sc)[1]
                np.testing.assert_array_equal(g_off[:, 0], g_off[:, 1])
                g_on = render(dataclasses.replace(m, analog_stereo=True), x, sidechain=sc)[1]
                self.assertGreater(float(np.max(np.abs(g_on[:, 0] - g_on[:, 1]))), 0.05, (link, sc))

    def test_fast_path_and_generic_loop_agree(self):
        x = stereo_program(0.8)
        v = apply_variant(dataclasses.replace(static_model(attack_ms=5.0, release_ms=60.0, hysteresis_db=1.0,
                                                           hysteresis_fitted=True), analog_stereo=True), 0.05, 7)
        g_fast = render(v, x)[1]
        g_exact = render(v, x, sidechain=True)[1]
        self.assertLess(float(np.max(np.abs(g_fast - g_exact))), 0.02)

    def test_channel_equals_a_plain_model_with_the_scaled_parameters(self):
        """With the independent link the L / R channel equals the mono render of a model whose
        parameters are scaled by hand (no gr_scale)."""
        x = stereo_program(0.6)
        off = {"L": dict(ANALOG_NEUTRAL, threshold_db=0.6, gain_db=0.4, attack_scale=1.2,
                         release_scale=0.85, detector_scale=1.15, gr_dist_scale=1.3, drive_scale=0.9),
               "R": dict(ANALOG_NEUTRAL, threshold_db=-0.6, gain_db=-0.4, attack_scale=0.8,
                         release_scale=1.2, detector_scale=0.9, gr_dist_scale=0.7, drive_scale=1.1)}
        bases = {
            "single": static_model(attack_ms=8.0, release_ms=90.0, hold_ms=15.0, release_lin_db_s=10.0,
                                   stereo_link="independent", detector="rms", rms_window_ms=15.0,
                                   output_stage="tanh", output_drive=1.5, gr_dist_enabled=True,
                                   gr_dist_k2=[2e-3, 1e-4], gr_dist_k3=[-4e-3, 2e-4], makeup_db=1.0),
            "dual": static_model(attack_ms=8.0, release_mode="dual", release_fast_ms=30.0,
                                 release_slow_ms=300.0, hold_ms=10.0, stereo_link="independent"),
            "auto": static_model(attack_ms=8.0, release_mode="auto", release_fast_ms=30.0,
                                 release_slow_ms=300.0, release_memory_ms=500.0, release_auto_depth=0.7,
                                 stereo_link="independent", hold_ms=5.0),
            "opto": opto_model(stereo_link="independent", opto_lin_db_s=8.0),
        }
        for name, m in bases.items():
            v = dataclasses.replace(m, analog_stereo=True, analog_offsets=off)
            yv, gv = render(v, x, sidechain=True)
            for c, side in ((0, "L"), (1, "R")):
                o = off[side]
                a, r, d = o["attack_scale"], o["release_scale"], o["detector_scale"]
                kw = dict(threshold_db=m.threshold_db - o["threshold_db"], makeup_db=m.makeup_db + o["gain_db"],
                          attack_ms=m.attack_ms * a, release_ms=m.release_ms * r, hold_ms=m.hold_ms * r,
                          release_lin_db_s=m.release_lin_db_s / r, release_fast_ms=m.release_fast_ms * r,
                          release_slow_ms=m.release_slow_ms * r, release_memory_ms=m.release_memory_ms * r,
                          rms_window_ms=m.rms_window_ms * d, detector_release_ms=m.detector_release_ms * d,
                          output_drive=m.output_drive * o["drive_scale"],
                          gr_dist_k2=[k * o["gr_dist_scale"] for k in m.gr_dist_k2],
                          gr_dist_k3=[k * o["gr_dist_scale"] for k in m.gr_dist_k3],
                          opto_charge_ms=[k * a for k in m.opto_charge_ms],
                          opto_release_ms=[k * r for k in m.opto_release_ms],
                          opto_lin_db_s=m.opto_lin_db_s / r, analog_stereo=False, analog_offsets={})
                ref = dataclasses.replace(m, **kw)
                yr, gr = render(ref, x[:, c:c + 1], sidechain=True)
                np.testing.assert_allclose(gv[:, c], gr[:, 0], atol=1e-8, err_msg=f"{name} {side}")
                np.testing.assert_allclose(yv[:, c], yr[:, 0], atol=1e-8, err_msg=f"{name} {side}")

    def test_scaled_params_keep_the_structure(self):
        m = opto_model(release_taus_ms=[[0.0, 100.0], [10.0, 50.0]], release_lin_db_s=4.0, opto_lin_db_s=3.0)
        s = analog_scaled_params(m, dict(ANALOG_NEUTRAL, attack_scale=2.0, release_scale=0.5))
        self.assertEqual(s.attack_ms, 2.0 * m.attack_ms)
        self.assertEqual(s.opto_charge_ms, [40.0, 200.0, 1200.0])
        self.assertEqual(s.opto_release_ms, [30.0, 200.0, 1250.0])
        self.assertEqual(s.release_taus_ms, [[0.0, 50.0], [10.0, 25.0]])
        self.assertEqual((s.release_lin_db_s, s.opto_lin_db_s), (8.0, 6.0))
        self.assertEqual((s.rms_window_ms, s.detector_release_ms), (m.rms_window_ms, m.detector_release_ms))


# ---------------------------------------------------------------------------
# node format version 5
# ---------------------------------------------------------------------------

def v5_model(**kw) -> CompressorParams:
    base = static_model(attack_ms=6.0, release_ms=120.0, curve=[[0.0, 0.0], [6.0, 3.0], [20.0, 12.0]])
    return apply_variant(dataclasses.replace(base, analog_stereo=True, **kw), 0.05, 424242)


class NodeV5Tests(unittest.TestCase):
    def test_layout_and_round_trip(self):
        self.assertEqual((nf.VERSION, nf.LENGTH_V5, nf.ANALOG_OFFSET), (5, 567, nf.LENGTH_V4))
        self.assertEqual(nf.ANALOG_COUNT, 21)
        self.assertEqual(nf.LENGTH_V5, nf.LENGTH_V4 + 1 + nf.ANALOG_COUNT)
        p = v5_model()
        d = nf.encode(p)
        self.assertEqual((d[0], d[1], d[2], len(d)), (7031.0, 5.0, 567.0, 567))
        self.assertTrue(all(float(np.float32(v)) == v for v in d))
        r = nf.decode(d)
        f32 = lambda v: float(np.float32(v))
        a = r["analog"]
        self.assertEqual((r["version"], a["enabled"], a["seed"]), (5, True, 424242))
        self.assertEqual(a["tolerance"], f32(0.05))
        for side in ("L", "R"):
            for k in ANALOG_TERMS:
                self.assertEqual(a["offsets"][side][k], f32(p.analog_offsets[side][k]), (side, k))
        # the block layout: [count, enabled, tolerance, seed, L x 9, R x 9]
        o = nf.ANALOG_OFFSET
        self.assertEqual(list(d[o:o + 4]), [21.0, 1.0, f32(0.05), 424242.0])
        self.assertEqual(d[o + 4], f32(p.analog_offsets["L"]["threshold_db"]))
        self.assertEqual(d[o + 4 + 9], f32(p.analog_offsets["R"]["threshold_db"]))
        # v5 = the v4 array of the same model plus the block
        plain4 = nf.encode(dataclasses.replace(p, analog_offsets={}), version=4)
        self.assertEqual(d[3:nf.LENGTH_V4], plain4[3:nf.LENGTH_V4])
        # a model that needs version 5 cannot be forced lower
        for v in (2, 3, 4):
            with self.assertRaises(ValueError):
                nf.encode(p, version=v)

    def test_lowest_version_and_older_versions_load(self):
        plain = static_model(curve=[[0.0, 0.0], [6.0, 3.0]])
        self.assertEqual(nf.encode(plain)[1], 2.0)
        self.assertEqual(nf.encode(dataclasses.replace(plain, analog_stereo=True))[1], 2.0)   # no offsets
        self.assertEqual(nf.encode(dataclasses.replace(plain, hysteresis_db=1.0))[1], 4.0)
        # the arrays of models without offsets are byte for byte what they were
        for v in (2, 4):
            d = nf.encode(plain, version=v)
            r = nf.decode(d)
            self.assertEqual((r["version"], r["analog"]["enabled"], r["analog"]["offsets"]), (v, False, {}))
        # a forced v5 for a model without offsets holds the neutral block
        r5 = nf.decode(nf.encode(plain, version=5))
        self.assertEqual(r5["analog"]["offsets"], {"L": ANALOG_NEUTRAL, "R": ANALOG_NEUTRAL})
        self.assertFalse(r5["analog"]["enabled"])
        # v1 and v3
        d2 = nf.encode(plain)
        d1 = list(d2[:nf.LENGTH_V1])
        d1[1], d1[2] = 1.0, float(nf.LENGTH_V1)
        self.assertEqual(nf.decode(d1)["version"], 1)
        from test_release_behaviours import three_model
        self.assertEqual(nf.decode(nf.encode(three_model()))["version"], 3)

    def test_decode_rejects_bad_blocks(self):
        good = nf.encode(v5_model())
        o = nf.ANALOG_OFFSET
        for idx, val in ((o, 20.0), (o, 21.5), (o + 1, 2.0), (o + 2, -0.1), (o + 3, 1.5), (o + 3, -1.0),
                         (o + 5, 0.0), (o + 4 + 9 + 3, -1.0)):
            d = list(good)
            d[idx] = val
            with self.assertRaises(ValueError, msg=(idx, val)):
                nf.decode(d)
        d = list(good)
        d[2] = 568.0
        with self.assertRaises(ValueError):
            nf.decode(d)

    def test_node_parameter_and_json(self):
        p = v5_model()
        self.assertEqual(nf.node_parameters(p)["Analogue Stereo"], 1.0)
        self.assertEqual(nf.node_parameters(dataclasses.replace(p, analog_stereo=False))["Analogue Stereo"], 0.0)
        self.assertNotIn("Analogue Stereo", nf.node_parameters(static_model()))
        self.assertEqual(nf.NODE_PARAMETER_ORDER.index("GR Distortion"), 14)
        self.assertEqual(nf.NODE_PARAMETER_ORDER.index("Analogue Stereo"), 15)
        with tempfile.TemporaryDirectory() as d:
            doc = json.loads(nf.write_node_json(p, Path(d) / "x.node.json").read_text(encoding="utf-8"))
        self.assertEqual((doc["version"], len(doc["data"]), doc["parameters"]["Analogue Stereo"]), (5, 567, 1.0))
        self.assertEqual([float(np.float32(v)) for v in doc["data"]], nf.encode(p))

    def test_core_header_constants(self):
        text = CORE_HEADER.read_text(encoding="utf-8")
        for const, value in (("kVersion", 5), ("kVersion4", 4), ("kAnalogCount", None)):
            mm = re.search(rf"constexpr int {const} = ([^;]+);", text)
            self.assertIsNotNone(mm, const)
            if value is not None:
                self.assertEqual(int(mm.group(1)), value, const)
        self.assertIn("constexpr int kLengthV5 = kAnalogOffset + 1 + kAnalogCount;", text)
        self.assertIn("// 567, version 5", text)
        m = re.search(r"enum AnalogTerm\s*\{(.*?)\};", text, re.S)
        names = [re.sub(r"\s*=.*", "", n.strip()) for n in re.sub(r"//[^\n]*", "", m.group(1)).split(",") if n.strip()]
        self.assertEqual(names, ["kAThreshold", "kAGrScale", "kAGain", "kAAttack", "kARelease", "kADetector",
                                 "kAGrDist", "kADrive", "kAHyst", "kAnalogTerms"])
        self.assertEqual(len(names) - 1, len(ANALOG_TERMS))
        self.assertEqual(3 + 2 * len(ANALOG_TERMS), nf.ANALOG_COUNT)
        text.encode("ascii")

    def test_node_header_and_loader(self):
        comp = COMP_HEADER.read_text(encoding="utf-8")
        comp.encode("ascii")
        m = re.search(r"enum Parameters\s*\{(.*?)\};", comp, re.S)
        names = [n.strip() for n in re.sub(r"//[^\n]*", "", m.group(1)).split(",") if n.strip()]
        self.assertEqual(names.index("GRDistortion"), 14)
        self.assertEqual(names.index("AnalogueStereo"), 15)
        self.assertEqual(names[-1], "NumParameters")
        self.assertIn('parameter::data p("Analogue Stereo");', comp)
        self.assertIn("case AnalogueStereo: core.setAnalogStereo(v > 0.5); break;", comp)
        self.assertIn("kLengthV5", comp)
        js = LOADER.read_text(encoding="utf-8")
        js.encode("ascii")
        self.assertIn('"Release Type", "GR Distortion", "Analogue Stereo"]', js)
        self.assertIn("VERSION_5 = 5;", js)
        self.assertIn("MODEL_LENGTH_V5 = 567;", js)

    def test_docs(self):
        text = DOC.read_text(encoding="utf-8")
        self.assertIn("| 14 | Analogue Stereo | 0/1 |", text)
        self.assertIn("567 floats", text)
        self.assertIn("Analogue Stereo", text)


# ---------------------------------------------------------------------------
# profiles and generated code
# ---------------------------------------------------------------------------

class ExportTests(unittest.TestCase):
    def test_toggle_is_the_last_parameter_of_every_profile(self):
        from complens.export import release_profile
        from test_release_behaviours import three_model
        for prof in profile_names():
            for model in (static_model(), static_model(analog_stereo=True), three_model()):
                specs = release_profile(prof, model)
                ids = [s.id for s in specs]
                self.assertEqual(ids[-2:], ["GR Distortion", "Analogue Stereo"], prof)
                last = specs[-1]
                self.assertEqual((last.field, last.minimum, last.maximum, last.step, last.default),
                                 ("analog_stereo", 0.0, 1.0, 1.0, 1.0 if model.analog_stereo else 0.0), prof)
                idx = len(specs) - 1
                cpp = generate_cpp_header(model, profile=prof)
                snex = generate_snex_header(model, profile=prof)
                self.assertIn(f"case {idx}: setAnalogStereo((int)(value + 0.5f)); break;", cpp, prof)
                self.assertIn(f"P == {idx}) {{ analogStereo = (float)v; }}", snex, prof)
                self.assertIn('ID="Analogue Stereo"', generate_network_xml(model, profile=prof))
                for text in (cpp, snex):
                    text.encode("ascii")
                    self.assertEqual(text.count("{") - text.count("}"), 0)
        # no existing index moves
        clone = get_profile("clone", static_model())
        self.assertEqual(clone[13].id, "GR Distortion")
        self.assertEqual(clone[14].id, "Analogue Stereo")


# ---------------------------------------------------------------------------
# C++ core against Python (needs MSVC)
# ---------------------------------------------------------------------------

try:
    import release_parity as rp
    import rev9_parity as r9
    HAVE_CPP = rp.cpp_available()
except Exception:                                    # pragma: no cover
    HAVE_CPP = False


@unittest.skipUnless(HAVE_CPP, "MSVC (or soundfile) is not available")
class CppParityTests(unittest.TestCase):
    """CompLensCore.h against the Python model on a stereo probe: GR RMS <= 0.05 dB and output RMS
    difference <= -80 dB re the output (the full table: tools/cpp_parity/rev9_parity.py)."""

    @classmethod
    def setUpClass(cls):
        rp.build_driver()
        cls.x = r9.stereo_probe(3.0)

    def check(self, p, link=None, analog=None):
        yc, gc = r9.run_cpp(p, self.x, analog=analog, link=r9.NODE_LINK[link] if link else None)
        pp = dataclasses.replace(p, stereo_link=link) if link else p
        yp, gp = r9.run_python(pp, self.x, False, analog=(bool(analog) if analog is not None else None))
        d = gc - gp
        self.assertLessEqual(float(np.sqrt(np.mean(d * d))), r9.GR_TOL)
        self.assertLessEqual(r9.rel_db(yc - yp, yp), r9.OUT_TOL)
        self.assertGreater(float(np.sqrt(np.mean((gp[:, 0] - gp[:, 1]) ** 2))), 0.05)   # L and R differ
        return yc, gc

    def test_release_modes(self):
        models = r9.base_models()
        for name in ("single", "program release", "dual", "legacy auto", "opto sum (la2a)", "opto max (ssl)"):
            p = dataclasses.replace(apply_variant(models[name], r9.TOLERANCE, r9.SEED), analog_stereo=True)
            self.check(p)

    def test_links(self):
        base = r9.base_models()["single"]
        for link in ("max", "mean", "sum", "independent"):
            p = dataclasses.replace(apply_variant(dataclasses.replace(base, stereo_link=link), r9.TOLERANCE, r9.SEED),
                                    analog_stereo=True)
            self.check(p)
        p = dataclasses.replace(apply_variant(base, r9.TOLERANCE, r9.SEED), analog_stereo=False)
        self.check(p, analog=1)                       # switched on through the node parameter

    def test_all_terms_exaggerated_with_the_full_model(self):
        models = r9.base_models()
        v = apply_variant(models["full (gr dist, hysteresis, tanh, rms, auto makeup)"], r9.TOLERANCE, r9.SEED)
        self.check(dataclasses.replace(v, analog_stereo=True, analog_offsets=r9.exaggerate(v.analog_offsets)))

    def test_switch_off_is_bit_identical_in_the_core(self):
        x = self.x
        for name in ("single", "opto sum (la2a)"):
            m = r9.base_models()[name]
            v = dataclasses.replace(apply_variant(m, r9.TOLERANCE, r9.SEED), analog_stereo=False)
            plain = dataclasses.replace(m, analog_stereo=False, analog_offsets={})
            self.assertLessEqual(nf.encode(plain)[1], 4.0)
            self.assertEqual(r9.digest(*r9.run_cpp(v, x)), r9.digest(*r9.run_cpp(plain, x)), name)
            on = dataclasses.replace(v, analog_stereo=True)
            self.assertNotEqual(r9.digest(*r9.run_cpp(on, x)), r9.digest(*r9.run_cpp(plain, x)), name)
            # switched off again at run time: the node default is on, the core ends up off
            yo, _ = r9.run_cpp(on, x, analog=0)
            yp, _ = r9.run_cpp(plain, x)
            np.testing.assert_array_equal(yo, yp)

    def test_runtime_switch_in_the_core(self):
        m = dataclasses.replace(apply_variant(r9.base_models()["single"], r9.TOLERANCE, r9.SEED), analog_stereo=False)
        yc, gc = r9.run_cpp(m, self.x, antoggles=[(20000, 1), (60000, 0), (61000, 1), (100000, 0)])
        self.assertTrue(np.all(np.isfinite(yc)))
        yp, gp = r9.run_python(m, self.x, False, toggles=[(20000, 1), (60000, 0), (61000, 1), (100000, 0)])
        d = gc - gp
        self.assertLessEqual(float(np.sqrt(np.mean(d * d))), r9.GR_TOL)

    def test_mono_stream_ignores_the_offsets_in_the_core(self):
        m = dataclasses.replace(apply_variant(r9.base_models()["single"], r9.TOLERANCE, r9.SEED), analog_stereo=True)
        plain = dataclasses.replace(m, analog_stereo=False, analog_offsets={})
        xm = self.x[:, :1]
        self.assertEqual(r9.digest(*r9.run_cpp(m, xm)), r9.digest(*r9.run_cpp(plain, xm)))


# ---------------------------------------------------------------------------
# generated headers render the variant (text level; the compiled parity follows)
# ---------------------------------------------------------------------------

def _distinct_offsets() -> dict:
    """Offsets whose nine terms differ between L and R and between the terms."""
    return {"L": {"threshold_db": 0.31, "gr_scale": 1.011, "gain_db": 0.17, "attack_scale": 1.023,
                  "release_scale": 0.981, "detector_scale": 1.037, "gr_dist_scale": 1.092,
                  "drive_scale": 1.013, "hyst_scale": 1.061},
            "R": {"threshold_db": -0.31, "gr_scale": 0.989, "gain_db": -0.17, "attack_scale": 0.977,
                  "release_scale": 1.019, "detector_scale": 0.965, "gr_dist_scale": 0.916,
                  "drive_scale": 0.987, "hyst_scale": 0.943}}


def header_models_for_text() -> dict[str, CompressorParams]:
    """A plain model, a plain model with every plain feature, a program table (extended code), an opto
    model (extended code) and a model with release behaviours."""
    from test_release_behaviours import three_model
    plain = static_model(hysteresis_db=1.5, output_stage="tanh", output_drive=1.5, gr_dist_enabled=True,
                         gr_dist_k2=[2.0e-3, 1.0e-4], gr_dist_k3=[-4.0e-3, 2.0e-4], auto_makeup=0.2)
    prog = static_model(release_mode="program", release_taus_ms=[[0.0, 100.0], [10.0, 400.0]],
                        hold_ms=5.0, release_lin_db_s=10.0)
    opto = static_model(release_mode="opto", opto_weights=[0.4, 0.6], opto_charge_ms=[10.0, 30.0],
                        opto_release_ms=[100.0, 800.0], opto_combine="sum", opto_lin_db_s=5.0)
    return {"plain": static_model(), "plain + features": plain, "program + hold + lin": prog,
            "opto": opto, "behaviours": three_model()}


def _between(text: str, start: str, end: str) -> str:
    a = text.index(start)
    return text[a:text.index(end, a)]


class HeaderTextTests(unittest.TestCase):
    """The generated C++ and SNEX headers bake the offsets and apply them where CompLensCore.h does."""

    @classmethod
    def setUpClass(cls):
        cls.models = header_models_for_text()
        cls.off = _distinct_offsets()

    def variant(self, name: str) -> CompressorParams:
        return dataclasses.replace(self.models[name], analog_stereo=True, analog_offsets=self.off)

    def test_no_offsets_means_no_variant_code(self):
        for name, m in self.models.items():
            for flag in (False, True):
                m = dataclasses.replace(m, analog_stereo=flag)
                for text in (generate_cpp_header(m), generate_snex_header(m)):
                    for marker in ("kAnalog", "processBlockAnalog", "processSampleAn", "anThr", "TimeSet",
                                   "updateTimeCoefficients", "updateCoeffsBase", "geOut", "tcDirty"):
                        self.assertNotIn(marker, text, (name, marker))
                    self.assertIn("nalogStereo", text)           # the parameter and the flag stay
        # a neutral block is not a variant either (the model has offsets, but they are all neutral):
        # it is rendered, the result equals the single model (checked in the compiled tests)
        neutral = dataclasses.replace(self.models["plain"], analog_stereo=True, analog_offsets=neutral_offsets())
        self.assertIn("processBlockAnalog", generate_cpp_header(neutral))

    def test_headers_are_ascii_and_balanced(self):
        for name in self.models:
            v = self.variant(name)
            for prof in ("clone", "la2a"):
                for text in (generate_cpp_header(v, profile=prof), generate_snex_header(v, profile=prof)):
                    text.encode("ascii")
                    self.assertEqual(text.count("{") - text.count("}"), 0, (name, prof))
                    self.assertEqual(text.count("(") - text.count(")"), 0, (name, prof))

    def test_cpp_bakes_the_offsets(self):
        from complens.export import _d
        for name in self.models:
            text = generate_cpp_header(self.variant(name))
            table = _between(text, "static constexpr double kAnalog[2][9] = {", "};")
            rows = re.findall(r"\{ ([^}]*) \}", table)
            self.assertEqual(len(rows), 2, name)
            for row, side in zip(rows, ("L", "R")):
                self.assertEqual([v.strip() for v in row.split(",")],
                                 [_d(self.off[side][t]) for t in ANALOG_TERMS], (name, side))

    def test_snex_bakes_the_offsets(self):
        from complens.export import _d, _f
        short = ("Thr", "Grs", "Gain", "Atk", "Rel", "Det", "Gds", "Drv", "Hys")
        for name in self.models:
            text = generate_snex_header(self.variant(name))
            for side in ("L", "R"):
                for s, t in zip(short, ANALOG_TERMS):
                    typ, lit = ("double", _d) if s in ("Atk", "Rel", "Det") else ("float", _f)
                    self.assertIn(f"\t{typ} an{s}{side} = {lit(self.off[side][t])};", text, (name, s, side))

    def test_cpp_applies_each_term_where_the_contract_says(self):
        for name in self.models:
            text = generate_cpp_header(self.variant(name))
            loop = _between(text, "void processBlockAnalog(", "void updateCoefficients()")
            order = ["loadTime(tcs_[0]);\n            const float d0 = detect(x0, 0);",   # detector, own set
                     "const float level = link(d0, d1, 2);",                             # then the link
                     "hysteresisAn(channel_[0], l0, hs0)",                               # hyst_scale
                     "targetGainReductionDb(l0 + thr0)",                                  # threshold after link + hysteresis
                     "const float ge0 = channel_[0].grDb * grs0;",                       # gr_scale after the ballistics
                     "gainCellAn(x0, gc0, channel_[0], ge0, gds0)",                      # GR distortion scale, effective GR
                     "dbToGain(post0 + ge0)",
                     "shape(", ", ds0);",                                                  # drive scale
                     "lastGainReductionDb_ = 0.5f * (ge0 + ge1);"]                         # reported GR = the applied one
            pos = -1
            for frag in order:
                nxt = loop.find(frag, pos + 1)
                self.assertGreater(nxt, pos, (name, frag))
                pos = nxt
            self.assertIn("const float post0 = -ge0 + parameters_.makeupDb + parameters_.outputGainDb + gain0", loop)
            self.assertIn("parameters_.grDistK2a * gds + parameters_.grDistK2b * gds * g", text)   # k2 and k3 scaled
            self.assertIn("parameters_.grDistK3a * gds + parameters_.grDistK3b * gds * g", text)
            self.assertIn("parameters_.outputDrive * driveScale", text)                           # the tanh drive only
            self.assertIn("parameters_.hysteresisDb * scale", text)
            # ballistics: attack / release / detector scales in the shared update, one set per channel + shared
            upd = _between(text, "void updateTimeCoefficients()", "void setBiquad")
            self.assertIn("parameters_.attackMs * anAtk_", upd)
            self.assertIn("parameters_.releaseMs * anRel_", upd)
            self.assertIn("parameters_.releaseFastMs * anRel_", upd)
            self.assertIn("parameters_.releaseSlowMs * anRel_", upd)
            self.assertIn("parameters_.releaseMemoryMs * anRel_", upd)
            self.assertIn("parameters_.detectorReleaseMs * anDet_", upd)
            self.assertIn("parameters_.rmsWindowMs * anDet_", upd)
            self.assertIn("parameters_.holdMs * (float)anRel_", upd)
            wrapper = _between(text, "    void updateCoefficients()\n    {\n        for (int c = 0", "void updateTimeCoefficients()")
            self.assertIn("anAtk_ = kAnalog[c][3];", wrapper)
            self.assertIn("anRel_ = kAnalog[c][4];", wrapper)
            self.assertIn("anDet_ = kAnalog[c][5];", wrapper)
            self.assertLess(wrapper.index("saveTime(tcs_[c])"), wrapper.index("saveTime(tcShared_)"))
            self.assertIn("anAtk_ = anRel_ = anDet_ = 1.0;", wrapper)
            # run-time dispatch: the switch and two channels; otherwise the original loop on the shared set
            self.assertIn("if (parameters_.analogStereo != 0 && nc > 1)", text)
            self.assertIn("loadSharedTime();", text)

    def test_cpp_extended_code_scales_the_opto_branches_the_programs_and_the_linear_rates(self):
        text = generate_cpp_header(self.variant("opto"))
        opto = _between(text, "void updateOptoCoefficients()", "// One sample of the opto recursion")
        self.assertIn("/ std::max((double)b.releaseMs, 0.1) * anRel_;", opto)     # release scale: tau, program, lin
        self.assertIn("(i == 0 ? (double)parameters_.attackMs : b.optoCharge[i]) * anAtk_", opto)
        self.assertIn("(double)parameters_.attackMs * anAtk_", opto)
        for fld in ("releaseScale", "releaseLinStep", "optoAc", "optoAr", "optoTr0", "optoTa", "optoLin"):
            self.assertRegex(text, rf"s\.{fld}(\[i\])? = {fld}_", fld)            # saved per channel
        # the program table and the linear release use releaseScale_, which carries anRel_
        self.assertIn("(float)(tau * releaseScale_)", generate_cpp_header(self.variant("program + hold + lin")))

    def test_snex_applies_each_term_where_the_contract_says(self):
        for name in self.models:
            text = generate_snex_header(self.variant(name))
            loop = _between(text, "void processSampleAn(", "void processSample(")
            order = ["loadTimeL();\n\t\tfloat d0 = processDetector(",
                     "float level = d0 > d1 ? d0 : d1;",
                     "float hh0 = 0.5f * (hysteresisDb * anHysL);",
                     "float t0 = targetGrDb(l0 + anThrL);",
                     "gr0 = ", "float ge0 = gr0 * anGrsL;", "geOut0 = ge0;",
                     "dbToGain(-ge0 + makeupDb + anGainL + autoMakeup * ge0)",
                     "gainCellAn0(x0, gc0, ge0, anGdsL)",
                     "float dr0 = outputDrive * anDrvL;"]
            pos = -1
            for frag in order:
                nxt = loop.find(frag, pos + 1)
                self.assertGreater(nxt, pos, (name, frag))
                pos = nxt
            self.assertIn("gdLp0 = gdLp0 + gdAlpha * (d - gdLp0);", text)
            self.assertIn("grDistK2a * gds + grDistK2b * gds * g", text)
            base = _between(text, "void updateCoeffsBase()", "void setReleaseTime")
            self.assertIn("attackMs * (float)anAtk", base)
            self.assertIn("releaseFastMs * (float)anRel", base)
            self.assertIn("releaseSlowMs * (float)anRel", base)
            self.assertIn("releaseMemoryMs * (float)anRel", base)
            self.assertIn("detectorReleaseMs * (float)anDet", base)
            self.assertIn("10.0f * (float)anDet", base)
            wrapper = _between(text, "\tvoid updateCoeffs()\n", "\tvoid saveTimeL()")
            self.assertLess(wrapper.index("saveTimeL();"), wrapper.index("saveTimeR();"))
            self.assertLess(wrapper.index("saveTimeR();"), wrapper.index("saveTimeS();"))
            self.assertIn("anAtk = anAtkL; anRel = anRelL; anDet = anDetL;", wrapper)
            self.assertIn("anAtk = anAtkR; anRel = anRelR; anDet = anDetR;", wrapper)
            self.assertIn("anAtk = 1.0; anRel = 1.0; anDet = 1.0;", wrapper)
            self.assertIn("if (stereo && analogStereo > 0.5f)", text)
            self.assertIn("loadTimeS();", text)

    def test_snex_extended_code_scales_the_opto_branches_and_the_linear_rates(self):
        text = generate_snex_header(self.variant("opto"))
        upd = _between(text, "void updateOptoCoeffs()", "float programTau(")
        self.assertIn("/ (double)Math.max(releaseMsRef, 0.1f) * anRel;", upd)
        self.assertIn("double atk = (double)attackMs * anAtk;", upd)
        for i in (1, 2, 3):
            self.assertIn(f"oCharge{i} * anAtk * 0.001 * sr", upd)
        self.assertIn("holdMs * (float)anRel", upd)
        for nme in ("relScale", "releaseLinStep", "oAc0", "oAc3", "oAr0", "oAr3", "oTr0", "oTa", "oLin", "holdSamples"):
            self.assertIn(f"tL_{nme} = {nme};", text, nme)
        # the plain core has no hold
        self.assertNotIn("holdSamples", generate_snex_header(self.variant("plain")))

    def test_feedback_models_detect_the_feedback_value_in_both_loops(self):
        # the C++ header stored x * gc but detected the input; a feedback model now switches the
        # detector input on parameters_.topology in the plain loop and in the analogue loop, and a
        # feed-forward model keeps its text (the hashes of test_release_behaviours pin that)
        for name in self.models:
            ff = generate_cpp_header(self.variant(name))
            self.assertEqual(self.variant(name).topology, "feedforward")
            self.assertNotIn("channel_[0].feedback : x0", ff, name)
            self.assertNotIn("const bool fb", ff, name)
            # the original detector lines of both loops
            self.assertIn("            float d0 = detect(x0, 0);\n"
                          "            float d1 = nc > 1 ? detect(x1, 1) : d0;\n", ff, name)
            self.assertIn("            const float d0 = detect(x0, 0);\n", ff, name)
            self.assertIn("            const float d1 = detect(x1, 1);\n", ff, name)
            fb = generate_cpp_header(dataclasses.replace(self.variant(name), topology="feedback"))
            self.assertIn("int topology = 1;", fb)
            plain = _between(fb, "    void processBlock(", "void process(float* left")
            self.assertIn("const bool fb = parameters_.topology != 0;", plain, name)
            self.assertIn("float d0 = detect(fb ? channel_[0].feedback : x0, 0);", plain, name)
            self.assertIn("float d1 = nc > 1 ? detect(fb ? channel_[1].feedback : x1, 1) : d0;", plain, name)
            an = _between(fb, "void processBlockAnalog(", "void updateCoefficients()")
            self.assertIn("const float d0 = detect(fb ? channel_[0].feedback : x0, 0);", an, name)
            self.assertIn("const float d1 = detect(fb ? channel_[1].feedback : x1, 1);", an, name)
            self.assertIn("channel_[0].feedback = x0 * gc0;", an)       # gc0 from ge0 = GR * gr_scale
            self.assertIn("const float gc0 = dbToGain(-ge0);", an)
            # without offsets: only the plain loop
            nofs = generate_cpp_header(dataclasses.replace(self.models[name], topology="feedback"))
            self.assertNotIn("processBlockAnalog", nofs)
            self.assertIn("float d0 = detect(fb ? channel_[0].feedback : x0, 0);", nofs, name)
            for text in (fb, nofs):
                text.encode("ascii")
                self.assertEqual(text.count("{") - text.count("}"), 0, name)

    def test_the_off_path_is_the_original_code(self):
        # the original sample loops are untouched; the variant only branches before them
        for name in ("plain", "opto"):
            v = self.variant(name)
            cpp = generate_cpp_header(v)
            ref = generate_cpp_header(dataclasses.replace(self.models[name], analog_stereo=True))
            body = _between(ref, "void processBlock(", "void process(float* left")
            self.assertIn(body.split("        for (int i = 0; i < numSamples; ++i)")[1][:400], cpp)
            snex = generate_snex_header(v)
            sref = generate_snex_header(dataclasses.replace(self.models[name], analog_stereo=True))
            sbody = _between(sref, "void processSample(", "template <typename ProcessDataType>")
            self.assertIn(sbody.split("float x0 = out0 * inputGain;")[1][:600], snex)


@unittest.skipUnless(HAVE_CPP, "MSVC (or soundfile) is not available")
class HeaderParityTests(unittest.TestCase):
    """The generated headers (SNEX compiled as plain C++ against a small shim) against the Python
    model: GR RMS <= 0.05 dB, output RMS difference <= -70 dB re the output (HEADER_OUT_TOL; the
    float32 headers are already near -74 to -84 dB without offsets);
    the full table is tools/cpp_parity/rev9_parity.py --what headers."""

    @classmethod
    def setUpClass(cls):
        cls.seconds = 2.5
        cls.x = r9.stereo_probe(cls.seconds)
        cls.cases = {name: (p, opt) for name, p, opt in r9.header_cases()}

    def check(self, name, kinds=("cpp", "snex"), lr=True):
        p, opt = self.cases[name]
        an = opt.get("analog")
        n = len(self.x)
        toggles = [(n // 3, 1), (2 * n // 3, 0)] if opt.get("toggles") == "thirds" else None
        for exact in (False, True):
            yp, gp = r9.run_python(p, self.x, exact, analog=(bool(an) if an is not None else None), toggles=toggles)
            for kind in kinds:
                yc, gc = r9.run_header(kind, p, self.x, "t_" + kind, analog=an, antoggles=toggles)
                d = (gc[:, 0] - gp.mean(axis=1)) if kind == "cpp" else (gc - gp)
                self.assertLessEqual(float(np.sqrt(np.mean(d * d))), r9.GR_TOL, (name, kind, exact))
                self.assertLessEqual(r9.rel_db(yc - yp, yp), r9.HEADER_OUT_TOL, (name, kind, exact))
        if lr:
            self.assertGreater(float(np.sqrt(np.mean((gp[:, 0] - gp[:, 1]) ** 2))), 0.05, name)   # L and R differ

    def test_plain_model(self):
        self.check("single")

    def test_extended_code_program_and_hold(self):
        self.check("program release")

    def test_dual_and_legacy_auto(self):
        self.check("dual")
        self.check("legacy auto")

    def test_opto(self):
        self.check("opto sum (la2a)")
        self.check("x4 offsets: opto max (ssl)")

    def test_the_four_links(self):
        self.check("single")                                  # max
        for link in ("mean", "sum", "independent"):
            self.check(f"single, link {link}")

    def test_all_terms_exaggerated_with_the_full_model(self):
        self.check("x4 offsets: full (gr dist, hysteresis, tanh, rms, auto makeup)")

    def test_run_time_switch(self):
        self.check("run-time switch (off/on/off)")
        self.check("switched by the parameter (model flag off)")

    def test_release_behaviours_switched_at_run_time(self):
        for only in ("fixed/auto", "program+lin"):
            rows = r9.header_behaviour_checks(6.0, only=only)
            self.assertEqual(len(rows), 2, only)               # cpp and snex
            for r in rows:
                self.assertTrue(r["ok"], r)

    def test_feedback_topology(self):
        # the detector hears x * gc of the previous sample (gc from the applied GR, * gr_scale with the
        # variant on), in the analogue loop and in the plain loop (no offsets)
        for name in r9.FEEDBACK_HEADER_MODELS:
            self.check(f"feedback: {name}")
            self.check(f"feedback, plain loop: {name}", lr=False)
        self.check("feedback: x4 single")                         # every term far above the noise
        self.check("feedback: run-time switch (off/on/off)")      # plain loop -> analogue loop -> plain loop

    def test_switch_off_and_mono_are_bit_identical_to_the_single_model(self):
        rows = r9.header_off_checks(2.0, only="off single")
        self.assertTrue(rows)
        for r in rows:
            self.assertTrue(r["ok"], r)
        for r in r9.header_off_checks(2.0, only="off opto"):
            self.assertTrue(r["ok"], r)


if __name__ == "__main__":
    unittest.main()
