"""Revision 8 DSP: hysteresis, gain-reduction distortion (with a runtime toggle), selectable
stereo link and node format version 4 (Python model, node format, exports, C++ core parity)."""

import dataclasses
import json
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
from complens.export import (EXPORT_STEREO_LINK, generate_cpp_header, generate_network_xml,
                             generate_snex_header, write_hise_export)
from complens.model import CompressorParams, UniversalCompressor
from complens.profiles import export_stereo_link, get_profile, profile_names

SR = 48000
CORE_HEADER = REPO / "hise" / "ThirdParty" / "src" / "CompLensCore.h"
COMP_HEADER = REPO / "hise" / "ThirdParty" / "CompLensComp.h"
LOADER = REPO / "hise" / "Scripts" / "complens_loader.js"
DOC = ROOT / "docs" / "HISE_INTEGRATION.md"

THR = -30.0


def static_model(**kw) -> CompressorParams:
    """Hard knee, ratio 4, threshold -30 dB, no measured curve and no sidechain filter:
    GR = 0.75 * (level_db + 30) above the threshold. Slow GR smoothing so the GR is steady
    under a sine (no gain ripple at the signal frequency)."""
    base = dict(threshold_db=THR, ratio=4.0, knee_db=0.0, knee_shape="hard", curve=[],
                detector="peak", detector_release_ms=50.0, attack_ms=50.0, release_ms=500.0,
                release_mode="single", makeup_db=0.0, mix=1.0, sidechain_filters=[])
    base.update(kw)
    return CompressorParams(**base)


def sine(freq: float, amp: float, seconds: float, sr: int = SR) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return amp * np.sin(2.0 * np.pi * freq * t)


def render(p: CompressorParams, x: np.ndarray, **kw):
    return UniversalCompressor(p, SR, x.shape[1] if x.ndim > 1 else 1).process(x, record_gr=True, **kw)


# ---------------------------------------------------------------------------
# hysteresis
# ---------------------------------------------------------------------------

def staircase(levels_db, dwell_s: float) -> np.ndarray:
    return np.concatenate([sine(1000.0, 10.0 ** (lv / 20.0), dwell_s) for lv in levels_db])


def settled_gr(gr: np.ndarray, n_steps: int, dwell_s: float) -> np.ndarray:
    n = int(dwell_s * SR)
    return np.array([float(np.mean(gr[k * n + int(0.8 * n):(k + 1) * n, 0])) for k in range(n_steps)])


def loop_width(h: float, target_gr: float = 6.0) -> float:
    """Input-domain width of the up / down loop at a GR of ``target_gr`` dB for a slow staircase."""
    up = np.arange(-36.0, -11.0, 2.0)
    levels = np.concatenate([up, up[-2::-1]])
    p = static_model(hysteresis_db=h, attack_ms=2.0, release_ms=20.0, detector_release_ms=20.0)
    dwell = 0.25
    _, gr = render(p, staircase(levels, dwell)[:, None])
    g = settled_gr(gr, len(levels), dwell)
    n = len(up)
    l_up = float(np.interp(target_gr, g[:n], up))
    l_dn = float(np.interp(target_gr, g[n - 1:][::-1], up))
    return l_up - l_dn


class HysteresisTests(unittest.TestCase):
    def test_staircase_loop_width_is_h(self):
        for h in (3.0, 5.0):
            w = loop_width(h)
            self.assertAlmostEqual(w, h, delta=0.05 * h, msg=f"h={h}: loop {w:.3f} dB")

    def test_off_has_no_loop_and_is_the_plain_model(self):
        self.assertAlmostEqual(loop_width(0.0), 0.0, delta=0.05)
        x = np.stack([sine(1000.0, 0.2, 0.4) * np.linspace(0.3, 1.0, int(0.4 * SR)),
                      sine(700.0, 0.1, 0.4)], axis=1)
        p = static_model()
        y0, g0 = render(p, x)
        yz, gz = render(dataclasses.replace(p, hysteresis_db=0.0), x)
        np.testing.assert_array_equal(y0, yz)
        np.testing.assert_array_equal(g0, gz)
        # a vanishing width degenerates to the plain model in the play-operator code path too
        yt, gt = render(dataclasses.replace(p, hysteresis_db=1e-300), x)
        np.testing.assert_array_equal(g0, gt)
        np.testing.assert_array_equal(y0, yt)

    def test_play_operator_state_holds_inside_the_band(self):
        h = 4.0
        for sidechain in (False, True):
            u = UniversalCompressor(static_model(hysteresis_db=h, detector_release_ms=0.01,
                                                 attack_ms=1.0, release_ms=5.0), SR, 1)

            def feed(db: float, n: int = 480) -> float:
                x = np.full((n, 1), 10.0 ** (db / 20.0))
                u.process(x, sidechain=(x if sidechain else None))
                return float(u.hyst_level[0])

            self.assertAlmostEqual(feed(-20.0), -20.0, places=6)       # initialised to the level
            held = feed(-20.0 + 1.9)                                   # inside +-h/2: no move
            self.assertAlmostEqual(held, -20.0, places=6)
            self.assertAlmostEqual(feed(-20.0 - 1.9), -20.0, places=6)
            self.assertAlmostEqual(feed(-20.0 + 1.0), -20.0, places=6)
            self.assertAlmostEqual(feed(-20.0 + 5.0), -20.0 + 5.0 - h / 2.0, places=6)   # pushed up
            self.assertAlmostEqual(feed(-20.0 + 5.0 - 1.9), -20.0 + 5.0 - h / 2.0, places=6)
            self.assertAlmostEqual(feed(-20.0 - 4.0), -20.0 - 4.0 + h / 2.0, places=6)   # pushed down

    def test_applies_to_feedback_dual_and_stereo(self):
        x = np.stack([sine(1000.0, 0.3, 0.5), sine(1300.0, 0.05, 0.5)], axis=1)
        for kw in (dict(topology="feedback"),
                   dict(release_mode="dual", release_fast_ms=20.0, release_slow_ms=300.0),
                   dict(stereo_link="independent"), dict(stereo_link="mean")):
            p = static_model(**kw)
            _, g0 = render(p, x)
            _, g1 = render(dataclasses.replace(p, hysteresis_db=3.0), x)
            self.assertFalse(np.array_equal(g0, g1), kw)
            self.assertTrue(np.all(np.isfinite(g1)))


class HysteresisMigrationTests(unittest.TestCase):
    """hysteresis_db is only a fitted value; the analyser's apparent loop is reported, not applied."""

    X = np.stack([sine(1000.0, 0.3, 0.5) * np.linspace(0.3, 1.0, SR // 2),
                  sine(700.0, 0.1, 0.5)], axis=1)

    def test_old_json_moves_to_apparent(self):
        d = static_model().to_dict()
        d.pop("hysteresis_fitted")
        d.pop("apparent_hysteresis_db")
        d["hysteresis_db"] = 1.48          # a model written before Revision 8
        p = CompressorParams.from_dict(d)
        self.assertEqual((p.hysteresis_db, p.apparent_hysteresis_db, p.hysteresis_fitted), (0.0, 1.48, False))
        with tempfile.TemporaryDirectory() as t:
            from complens.model import load_params, save_params
            f = Path(t) / "m.json"
            f.write_text(json.dumps(d), encoding="utf-8")
            q = load_params(f)
            self.assertEqual((q.hysteresis_db, q.apparent_hysteresis_db), (0.0, 1.48))
        self.assertEqual(nf.encode(p)[1], 2.0)           # no v4 for an apparent loop
        self.assertEqual(nf.encode(p), nf.encode(static_model()))

    def test_apparent_is_not_applied(self):
        plain = static_model()
        d = plain.to_dict()
        d["hysteresis_db"] = 2.0
        d.pop("hysteresis_fitted")
        old = CompressorParams.from_dict(d)
        y0, g0 = render(plain, self.X)
        y1, g1 = render(old, self.X)
        np.testing.assert_array_equal(y0, y1)
        np.testing.assert_array_equal(g0, g1)
        y2, g2 = render(dataclasses.replace(plain, apparent_hysteresis_db=2.0), self.X)
        np.testing.assert_array_equal(g0, g2)

    def test_fitted_is_applied_and_round_trips(self):
        d = static_model().to_dict()
        d["hysteresis_db"] = 3.0
        d["hysteresis_fitted"] = True
        p = CompressorParams.from_dict(d)
        self.assertEqual((p.hysteresis_db, p.hysteresis_fitted), (3.0, True))
        _, g0 = render(static_model(), self.X)
        _, g1 = render(p, self.X)
        self.assertFalse(np.array_equal(g0, g1))
        self.assertEqual(nf.encode(p)[1], 4.0)
        # writing a non-zero hysteresis always flags it fitted, and it survives a reload
        w = dataclasses.replace(static_model(), hysteresis_db=1.5).to_dict()
        self.assertTrue(w["hysteresis_fitted"])
        self.assertEqual(CompressorParams.from_dict(w).hysteresis_db, 1.5)
        self.assertNotIn("hysteresis_fitted", {k for k, v in static_model().to_dict().items() if v is True})


# ---------------------------------------------------------------------------
# GR distortion
# ---------------------------------------------------------------------------

K2 = [0.08, 0.002]
K3 = [-0.5, -0.015]


def harmonics(y: np.ndarray, f0: float = 1000.0, seconds_tail: float = 0.5) -> tuple[complex, complex, complex]:
    """One-sided phasors of the fundamental, H2 and H3 over the last ``seconds_tail`` (an integer
    number of periods)."""
    n = int(seconds_tail * SR)
    seg = y[-n:]
    t = np.arange(n) / SR
    return tuple(2.0 / n * np.sum(seg * np.exp(-2j * np.pi * k * f0 * t)) for k in (1, 2, 3))


class GrDistortionTests(unittest.TestCase):
    def model(self, **kw):
        return static_model(**dict(dict(gr_dist_enabled=True, gr_dist_k2=list(K2),
                                        gr_dist_k3=list(K3)), **kw))

    def test_relative_h2_h3_match_the_contract(self):
        for amp_db in (-20.0, -14.0, -8.0):
            ain = 10.0 ** (amp_db / 20.0)
            for sidechain in (False, True):
                x = sine(1000.0, ain, 2.0)[:, None]
                y, gr = render(self.model(), x, sidechain=(x if sidechain else None))
                g = float(np.mean(gr[-SR // 2:, 0]))
                self.assertAlmostEqual(g, 0.75 * (amp_db - THR), delta=0.2)
                a = ain * 10.0 ** (-g / 20.0)                 # amplitude at the gain cell
                c2 = K2[0] * g + K2[1] * g * g
                c3 = K3[0] * g + K3[1] * g * g
                a1, a2, a3 = harmonics(y[:, 0])
                h2 = (a2 / a1 ** 2 * abs(a1)).real            # signed, phase independent
                h3 = (a3 / a1 ** 3 * abs(a1) ** 2).real
                self.assertAlmostEqual(h2 / (c2 * a / 2.0), 1.0, delta=0.05,
                                       msg=f"H2 at {amp_db} dB (G={g:.2f}): {h2:.5f} vs {c2 * a / 2:.5f}")
                self.assertAlmostEqual(h3 / (c3 * a * a / 4.0), 1.0, delta=0.05,
                                       msg=f"H3 at {amp_db} dB (G={g:.2f}): {h3:.5f} vs {c3 * a * a / 4:.5f}")

    def test_no_dc_in_the_output(self):
        x = sine(1000.0, 10.0 ** (-8.0 / 20.0), 2.5)[:, None]
        y, gr = render(self.model(), x)
        g = float(np.mean(gr[-SR // 2:, 0]))
        a = 10.0 ** (-8.0 / 20.0) * 10.0 ** (-g / 20.0)
        dc_raw = (K2[0] * g + K2[1] * g * g) * a * a / 2.0           # DC of c2 v^2 without the blocker
        self.assertGreater(dc_raw, 5e-4)
        self.assertLess(abs(float(np.mean(y[-SR // 2:, 0]))), 1e-6)
        y2, _ = render(self.model(gr_dist_dc_hz=0.0), x)              # no blocker: the DC is there
        self.assertAlmostEqual(float(np.mean(y2[-SR // 2:, 0])) / dc_raw, 1.0, delta=0.05)

    def test_disabled_is_bit_identical(self):
        x = np.stack([sine(1000.0, 0.3, 0.5), sine(1300.0, 0.1, 0.5)], axis=1)
        plain = static_model()
        for sidechain in (False, True):
            kw = dict(sidechain=x) if sidechain else {}
            y0, g0 = render(plain, x, **kw)
            for p in (static_model(gr_dist_enabled=False, gr_dist_k2=list(K2), gr_dist_k3=list(K3)),
                      static_model(gr_dist_enabled=True),                   # all coefficients 0
                      static_model(gr_dist_enabled=True, gr_dist_k2=[0.0, 0.0], gr_dist_k3=[0.0, 0.0])):
                y1, g1 = render(p, x, **kw)
                np.testing.assert_array_equal(y0, y1)
                np.testing.assert_array_equal(g0, g1)
        # a runtime toggle to off gives the plain output too
        u = UniversalCompressor(self.model(), SR, 2)
        u.set_gr_dist(False)
        y1, _ = u.process(x)
        np.testing.assert_array_equal(render(plain, x)[0], y1)

    def test_runtime_toggle_is_safe(self):
        rng = np.random.default_rng(7)
        x = np.stack([sine(1000.0, 0.5, 3.0), sine(1300.0, 0.4, 3.0)], axis=1)
        x += rng.standard_normal(x.shape) * 0.01
        u = UniversalCompressor(self.model(gr_dist_enabled=False), SR, 2)
        self.assertFalse(u.gr_dist_on)
        outs = []
        for k in range(30):
            u.set_gr_dist(k % 2 == 0)
            o, _ = u.process(x[k * 4800:(k + 1) * 4800])
            outs.append(o)
        y = np.concatenate(outs)
        self.assertTrue(np.all(np.isfinite(y)))
        self.assertLess(float(np.max(np.abs(y))), 2.0)
        u.set_gr_dist(True)
        self.assertTrue(u.gr_dist_on)
        self.assertTrue(np.all(u.gd_lp == 0.0))       # a change clears the DC tracker
        # the default of the toggle is the model's gr_dist_enabled
        self.assertTrue(UniversalCompressor(self.model(), SR, 2).gr_dist_on)

    def test_silence_stays_silent(self):
        u = UniversalCompressor(self.model(), SR, 2)
        y, gr = u.process(np.zeros((SR // 2, 2)), record_gr=True)
        self.assertTrue(np.all(y == 0.0))
        self.assertTrue(np.all(np.isfinite(gr)))
        # loud, then silence: the polynomial and the blocker decay without NaN
        x = np.concatenate([sine(1000.0, 0.8, 0.3), np.zeros(SR)])[:, None]
        y, _ = render(self.model(), x)
        self.assertTrue(np.all(np.isfinite(y)))
        self.assertLess(float(np.max(np.abs(y[-1000:]))), 1e-6)

    def test_generic_and_fast_paths_agree(self):
        x = np.stack([sine(1000.0, 0.3, 1.5), sine(1300.0, 0.1, 1.5)], axis=1)
        yf, gf = render(self.model(), x)
        yg, gg = render(self.model(), x, sidechain=x)
        self.assertLess(float(np.max(np.abs(gf - gg))), 0.01)
        self.assertLess(float(np.max(np.abs(yf - yg))), 1e-3)


# ---------------------------------------------------------------------------
# stereo link
# ---------------------------------------------------------------------------

def level_to_gr(level: float) -> float:
    return 0.75 * (20.0 * np.log10(level) - THR)


class StereoLinkTests(unittest.TestCase):
    L_AMP = 10.0 ** (-10.0 / 20.0)      # loud channel, -10 dBFS peak
    R_AMP = 10.0 ** (-31.0 / 20.0)      # quiet channel, below the threshold (-30 dB) on its own

    def gr(self, link: str, sidechain: bool) -> tuple[float, float]:
        x = np.stack([sine(1000.0, self.L_AMP, 1.5), sine(1300.0, self.R_AMP, 1.5)], axis=1)
        _, gr = render(static_model(stereo_link=link, detector_release_ms=100.0), x,
                       sidechain=(x if sidechain else None))
        return float(np.mean(gr[-SR // 2:, 0])), float(np.mean(gr[-SR // 2:, 1]))

    def test_four_modes_on_an_l_loud_r_quiet_signal(self):
        a_l, a_r = self.L_AMP, self.R_AMP
        expect = {"max": level_to_gr(max(a_l, a_r)),
                  "mean": level_to_gr(np.sqrt(0.5 * (a_l * a_l + a_r * a_r))),
                  "sum": level_to_gr(a_l + a_r)}
        for sidechain in (False, True):
            res = {m: self.gr(m, sidechain) for m in ("max", "mean", "independent", "sum")}
            msg = f"sidechain={sidechain}: {res}"
            # max: L-driven on both channels
            self.assertAlmostEqual(res["max"][0], res["max"][1], places=6, msg=msg)
            self.assertAlmostEqual(res["max"][0], expect["max"], delta=0.15, msg=msg)
            # independent: R is not compressed, L as for max
            self.assertAlmostEqual(res["independent"][1], 0.0, places=6, msg=msg)
            self.assertAlmostEqual(res["independent"][0], res["max"][0], delta=0.01, msg=msg)
            # sum > max; mean between independent-R and max
            self.assertGreater(res["sum"][0], res["max"][0] + 0.3, msg=msg)
            self.assertAlmostEqual(res["sum"][0], expect["sum"], delta=0.15, msg=msg)
            self.assertAlmostEqual(res["sum"][0], res["sum"][1], places=6, msg=msg)
            self.assertLess(res["mean"][0], res["max"][0] - 0.5, msg=msg)
            self.assertGreater(res["mean"][0], res["independent"][1] + 1.0, msg=msg)
            self.assertAlmostEqual(res["mean"][0], expect["mean"], delta=0.15, msg=msg)

    def test_export_link_values(self):
        self.assertEqual(EXPORT_STEREO_LINK, ("max", "mean", "independent", "sum"))
        self.assertEqual([export_stereo_link(m) for m in ("max", "mean", "independent", "sum")],
                         [0, 1, 2, 3])
        # the node keeps its own order, documented
        self.assertEqual(nf.STEREO_LINK, ("max", "mean", "sum", "independent"))
        d = nf.encode(static_model(stereo_link="sum"))
        self.assertEqual(d[nf.HEADER + nf.SCALARS.index("stereo_link")], 2.0)
        spec = {s.id: s for s in get_profile("clone", static_model(stereo_link="sum"))}["Stereo Link"]
        self.assertEqual((spec.minimum, spec.maximum, spec.default), (0.0, 3.0, 3.0))
        for m, v in (("max", 0.0), ("mean", 1.0), ("independent", 2.0), ("sum", 3.0)):
            sp = {s.id: s for s in get_profile("clone", static_model(stereo_link=m))}["Stereo Link"]
            self.assertEqual(sp.default, v, m)


# ---------------------------------------------------------------------------
# node format version 4
# ---------------------------------------------------------------------------

def rev8_model(**kw) -> CompressorParams:
    base = dict(hysteresis_db=1.25, gr_dist_enabled=True, gr_dist_k2=[0.08, 0.002],
                gr_dist_k3=[-0.5, -0.015], gr_dist_dc_hz=7.5, stereo_link="sum")
    base.update(kw)
    return static_model(**base)


class NodeV4Tests(unittest.TestCase):
    def test_layout_and_round_trip(self):
        self.assertEqual((nf.VERSION, nf.LENGTH_V4, nf.GRD_OFFSET), (5, 545, nf.LENGTH_V3))   # Revision 9: VERSION 5
        self.assertEqual(nf.LENGTH_V4, nf.LENGTH_V3 + 1 + len(nf.GRD_FIELDS))
        p = rev8_model()
        d = nf.encode(p)
        self.assertEqual((d[0], d[1], d[2], len(d)), (7031.0, 4.0, 545.0, 545))
        self.assertTrue(all(float(np.float32(v)) == v for v in d))
        r = nf.decode(d)
        self.assertEqual(r["version"], 4)
        f32 = lambda v: float(np.float32(v))
        self.assertEqual(r["hysteresis_db"], f32(1.25))
        self.assertEqual(r["gr_dist"], {"enabled": True, "k2": [f32(0.08), f32(0.002)],
                                        "k3": [f32(-0.5), f32(-0.015)], "dc_hz": 7.5})
        self.assertEqual(r["names"]["stereo_link"], "sum")
        # a model that needs version 4 cannot be forced lower
        for v in (2, 3):
            with self.assertRaises(ValueError):
                nf.encode(p, version=v)

    def test_lowest_version_that_holds_the_model(self):
        plain = static_model()
        self.assertEqual(nf.encode(plain)[1], 2.0)
        self.assertEqual(len(nf.encode(plain)), 337)
        self.assertEqual(nf.encode(static_model(hysteresis_db=1.0))[1], 4.0)
        self.assertEqual(nf.encode(static_model(gr_dist_enabled=True))[1], 4.0)
        self.assertEqual(nf.encode(static_model(gr_dist_k3=[0.0, 1e-3]))[1], 4.0)
        # coefficients 0, disabled: still a plain model
        self.assertEqual(nf.encode(static_model(gr_dist_k2=[0.0, 0.0]))[1], 2.0)

    def test_plain_model_forced_to_v4_differs_only_in_header_and_block(self):
        for p in (static_model(), static_model(release_mode="opto", opto_weights=[1.0],
                                                opto_charge_ms=[5.0], opto_release_ms=[100.0])):
            base = nf.encode(p, version=3) if nf.encode(p)[1] >= 3 else nf.encode(p, version=3)
            v4 = nf.encode(p, version=4)
            self.assertEqual(len(v4), 545)
            self.assertEqual(v4[3:nf.LENGTH_V3], base[3:nf.LENGTH_V3])
            self.assertEqual(v4[:1], base[:1])
            self.assertEqual((v4[1], v4[2]), (4.0, 545.0))
            self.assertEqual(v4[nf.GRD_OFFSET:], [7.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0])
        # the scalar block and every older section are those of the version 2 array
        v2 = nf.encode(static_model())
        v4 = nf.encode(static_model(), version=4)
        self.assertEqual(v4[3:nf.LENGTH_V2], v2[3:nf.LENGTH_V2])

    def test_v1_to_v3_still_decode(self):
        plain = static_model(stereo_link="independent")
        d2 = nf.encode(plain)
        d3 = nf.encode(plain, version=3)
        v1 = [d2[0], 1.0, float(nf.LENGTH_V1)] + d2[3:nf.LENGTH_V1]
        for d, ver in ((v1, 1), (d2, 2), (d3, 3)):
            r = nf.decode(d)
            self.assertEqual(r["version"], ver)
            self.assertEqual(r["hysteresis_db"], 0.0)
            self.assertFalse(r["gr_dist"]["enabled"])
            self.assertEqual(r["names"]["stereo_link"], "independent")
        self.assertEqual(nf.decode(d3)["length"], 537)

    def test_decode_rejects_bad_v4_blocks(self):
        good = nf.encode(rev8_model())
        o = nf.GRD_OFFSET
        for idx, val in ((o, 6.0), (o, 7.5), (o + 1, -1.0), (o + 2, 2.0), (o + 2, 0.5),
                         (o + 7, -1.0), (o + 3, float("nan"))):
            bad = list(good)
            bad[idx] = val
            with self.assertRaises(ValueError, msg=(idx, val)):
                nf.decode(bad)
        with self.assertRaises(ValueError):
            nf.decode(good[:-1])
        self.assertEqual(nf.decode(good + [1.0])["length"], 545)    # trailing floats ignored

    def test_node_parameter_list_has_gr_distortion_at_14(self):
        self.assertEqual(nf.NODE_PARAMETER_ORDER.index("GR Distortion"), 14)
        self.assertEqual(nf.NODE_PARAMETER_ORDER[13], "Release Type")
        text = COMP_HEADER.read_text(encoding="utf-8")
        m = re.search(r"enum Parameters\s*\{(.*?)\};", text, re.S)
        names = [n.strip() for n in re.sub(r"//[^\n]*", "", m.group(1)).split(",") if n.strip()]
        names = [re.sub(r"\s*=.*", "", n) for n in names][:-1]               # drop NumParameters
        norm = lambda n: re.sub(r"[^a-z]", "", n.lower())
        self.assertEqual([norm(n) for n in names], [norm(n) for n in nf.NODE_PARAMETER_ORDER])
        self.assertIn('parameter::data p("GR Distortion");', text)
        self.assertIn("core.setGrDistortion(v > 0.5)", text)
        # the model default of the toggle is in the node file for a version 4 model
        self.assertEqual(nf.node_parameters(rev8_model())["GR Distortion"], 1.0)
        self.assertEqual(nf.node_parameters(rev8_model(gr_dist_enabled=False))["GR Distortion"], 0.0)
        self.assertNotIn("GR Distortion", nf.node_parameters(static_model()))
        self.assertEqual(nf.node_parameters(rev8_model())["Stereo Link"], 2.0)       # node order: sum
        with tempfile.TemporaryDirectory() as d:
            path = nf.write_node_json(rev8_model(), Path(d) / "x.node.json")
            doc = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual((doc["version"], len(doc["data"])), (4, 545))
        self.assertEqual(doc["parameters"]["GR Distortion"], 1.0)

    def test_core_header_and_loader_know_version_4(self):
        text = CORE_HEADER.read_text(encoding="utf-8")
        for const, value in (("kVersion", 5), ("kVersion4", 4), ("kVersion3", 3), ("kGrdCount", nf.GRD_COUNT)):
            m = re.search(rf"constexpr int {const} = (\d+);", text)
            self.assertIsNotNone(m, const)
            self.assertEqual(int(m.group(1)), value, const)
        self.assertIn("constexpr int kGrdOffset = kLengthV3;", text)
        self.assertIn("constexpr int kLengthV4 = kGrdOffset + 1 + kGrdCount;", text)
        loader = LOADER.read_text(encoding="utf-8")
        self.assertIn("MODEL_LENGTH_V4 = 545", loader)
        self.assertIn("VERSION_4 = 4", loader)
        self.assertIn('"GR Distortion"', loader)
        for f in (CORE_HEADER, COMP_HEADER, LOADER):
            f.read_bytes().decode("ascii")


# ---------------------------------------------------------------------------
# exports
# ---------------------------------------------------------------------------

class ExportTests(unittest.TestCase):
    def test_stereo_link_has_four_modes_in_both_headers(self):
        for link, v in (("max", 0), ("mean", 1), ("independent", 2), ("sum", 3)):
            p = static_model(stereo_link=link)
            cpp, snex = generate_cpp_header(p), generate_snex_header(p)
            self.assertIn(f"int stereoLink = {v};", cpp, link)
            self.assertRegex(snex, rf"float stereoLink = {float(v)};")
        cpp = generate_cpp_header(static_model())
        self.assertIn("std::clamp(v, 0, 3)", cpp)
        self.assertIn("if (parameters_.stereoLink == 3)", cpp)       # sum
        self.assertIn("return nc > 1 ? a + b : a;", cpp)
        self.assertIn("if (parameters_.stereoLink == 2)", cpp)       # independent
        snex = generate_snex_header(static_model())
        self.assertIn("stereoLink > 2.5f", snex)                       # sum
        self.assertIn("stereoLink > 1.5f && stereoLink < 2.5f", snex)  # independent
        self.assertIn("0 max, 1 mean, 2 independent, 3 sum", cpp)
        # sum is not mapped to independent any more
        self.assertNotIn("stereoLink = 2;", generate_cpp_header(static_model(stereo_link="sum")))

    def test_gr_distortion_parameter_in_every_profile(self):
        for prof in profile_names():
            specs = get_profile(prof, static_model(gr_dist_enabled=True))
            last = specs[-2]       # Revision 9 appends Analogue Stereo after it
            self.assertEqual((last.id, last.field, last.minimum, last.maximum, last.default),
                             ("GR Distortion", "gr_dist_enabled", 0.0, 1.0, 1.0), prof)
            self.assertEqual(get_profile(prof, static_model())[-2].default, 0.0)
            idx = len(specs) - 2
            cpp = generate_cpp_header(static_model(), profile=prof)
            snex = generate_snex_header(static_model(), profile=prof)
            self.assertIn(f"case {idx}: setGrDistortion((int)(value + 0.5f)); break;", cpp, prof)
            self.assertIn(f"P == {idx}) {{ setGrDistortion(v > 0.5); }}", snex, prof)
            xml = generate_network_xml(static_model(), profile=prof)
            self.assertIn('ID="GR Distortion"', xml)
        clone = get_profile("clone", static_model())
        # existing indices are unchanged: clone had 13 parameters, the new one is appended
        self.assertEqual([s.id for s in clone][:13], [
            "Threshold", "Ratio", "Knee", "Attack", "Release", "Makeup", "Mix", "Detector",
            "Topology", "SC HPF", "SC LPF", "Stereo Link", "Output Drive"])
        self.assertEqual(clone[13].id, "GR Distortion")

    def test_generated_text_has_the_new_dsp(self):
        p = rev8_model()
        cpp, snex = generate_cpp_header(p), generate_snex_header(p)
        for text in (cpp, snex):
            text.encode("ascii")
            self.assertEqual(text.count("{") - text.count("}"), 0)
            self.assertIn("hysteresisDb", text)
            self.assertIn("grDistK2a", text)
            self.assertIn("grDistK3b", text)
        self.assertIn("float hysteresisDb = 1.25f;", cpp)
        self.assertIn("int grDistEnabled = 1;", cpp)
        self.assertIn("float grDistK2b = 0.002f;", cpp)
        self.assertIn("float grDistDcHz = 7.5f;", cpp)
        self.assertIn("void setGrDistortion(int v)", cpp)
        self.assertIn("float gainCell(", cpp)
        self.assertIn("float hysteresis(ChannelState& c, float levelDb)", cpp)
        self.assertIn("void setGrDistortion(bool on)", snex)
        self.assertIn("float gainCell0(float x, float gc)", snex)
        self.assertIn("targetGrDb(hyst0)", snex)
        with tempfile.TemporaryDirectory() as d:
            files = write_hise_export(p, d)
            readme = files["readme"].read_text(encoding="utf-8")
        self.assertIn("Stereo Link values (SNEX and C++ headers): 0 max, 1 mean, 2 independent, 3 sum", readme)
        self.assertIn("GR Distortion", readme)

    def test_no_existing_index_moves_with_release_behaviours(self):
        from complens.export import release_profile
        from test_release_behaviours import three_model
        m3 = three_model()
        plain = static_model()
        for prof in profile_names():
            head_ids = [s.id for s in get_profile(prof, plain)
                        if s.field not in ("gr_dist_enabled", "analog_stereo")]
            for model in (plain, m3):
                specs = release_profile(prof, model)
                ids = [s.id for s in specs]
                self.assertEqual(ids[-2:], ["GR Distortion", "Analogue Stereo"], prof)
                old = [i for i in ids if i not in ("GR Distortion", "Analogue Stereo")]
                if model is plain:
                    self.assertEqual(old, head_ids, prof)
                else:
                    # the Release selector replaces Release in place, or is appended before GR Distortion
                    exp = head_ids if "Release" in head_ids else head_ids + ["Release"]
                    self.assertEqual(old, exp, prof)
                gi = len(specs) - 2
                cpp = generate_cpp_header(model, profile=prof)
                snex = generate_snex_header(model, profile=prof)
                self.assertIn(f"case {gi}: setGrDistortion(", cpp, prof)
                self.assertIn(f"P == {gi}) {{ setGrDistortion(", snex, prof)
                ri = ids.index("Release") if "Release" in ids else None
                if ri is not None and model is m3:
                    self.assertIn(f"case {ri}: setReleaseBehaviour(", cpp, prof)
                    self.assertIn(f"P == {ri}) {{ setReleaseBehaviour(", snex, prof)
        la = [s.id for s in release_profile("la2a", m3)]
        self.assertEqual(la, ["Input Drive", "Peak Reduction", "Output Gain", "Release", "GR Distortion",
                              "Analogue Stereo"])
        self.assertEqual((la.index("Release"), la.index("GR Distortion")), (3, 4))

    def test_docs_list_the_four_way_mapping(self):
        text = DOC.read_text(encoding="utf-8")
        self.assertIn("| 11 | Stereo Link | 0..3 |", text)
        self.assertIn("0 max, 1 mean, 2 independent, 3 sum", text)
        self.assertIn("| 13 | GR Distortion | 0/1 |", text)
        self.assertIn("545 floats", text)


class HeadIdentityGuard(unittest.TestCase):
    """Plain models render exactly as at HEAD (520052d, before Revision 8). The hashes are the
    SHA-256 of the float32 output / GR of UniversalCompressor on a fixed stereo signal, taken from
    the HEAD model.py (the generated-text hashes in test_release_behaviours were re-pinned, so
    this guards the audio itself; the compiled headers were also compared bit-for-bit once)."""

    HASHES = {
        "single": ("ba491e5b32e01ef8c38b4d827fddcc97b658c3569113d4bf246ce437f033bcbd",
                   "9330976eb343a39856d2e2bddb1917a11b307d85e4a2b08b8c257e6d7c3f6551"),
        "dual": ("149504c16f7c00e7e01a4ecc2e30c384380eb93e1b7c1cb834715be345f03c6c",
                 "05882b2079fec308dce075dd291125da00bf5d53827fba56dbb68a0cb7767cab"),
        "auto": ("27ecea48915fa2ad62dbdff09760f5407e032a822a911977b2b3e330c48e453b",
                 "f8538c0d460beb594b201006b152fec1c926b5b666be9377d8e068290762b0f7"),
    }

    def test_plain_models_match_head_audio(self):
        import hashlib
        from test_release_behaviours import OLD_MODELS
        tt = np.arange(SR) / SR
        x = np.stack([np.sin(2 * np.pi * 1000 * tt) * np.linspace(0.05, 0.9, SR),
                      0.2 * np.sin(2 * np.pi * 1300 * tt)], axis=1)
        for name, p in OLD_MODELS.items():
            y, g = UniversalCompressor(CompressorParams.from_dict(p.to_dict()), SR, 2).process(x, record_gr=True)
            got = (hashlib.sha256(y.astype("<f4").tobytes()).hexdigest(),
                   hashlib.sha256(g.astype("<f4").tobytes()).hexdigest())
            self.assertEqual(got, self.HASHES[name], name)


# ---------------------------------------------------------------------------
# C++ core and generated headers against Python (needs MSVC)
# ---------------------------------------------------------------------------

try:
    import release_parity as rp
    import rev8_parity as r8
    HAVE_CPP = rp.cpp_available()
except Exception:      # pragma: no cover - missing soundfile / MSVC
    HAVE_CPP = False


@unittest.skipUnless(HAVE_CPP, "MSVC (or soundfile) is not available")
class CppParityTests(unittest.TestCase):
    """CompLensCore.h against the Python model on a stereo probe: GR RMS <= 0.05 dB and output
    RMS difference <= -80 dB re the output (the full table: tools/cpp_parity/rev8_parity.py)."""

    @classmethod
    def setUpClass(cls):
        rp.build_driver()
        cls.x = r8.stereo_probe(3.0)

    def check(self, p, link=None, grdist=None, toggles=None):
        yc, gc = r8.run_cpp(p, self.x, link=r8.NODE_LINK[link] if link else None,
                            grdist=1 if grdist else None, toggles=toggles)
        pp = dataclasses.replace(p, stereo_link=link) if link else p
        yp, gp = r8.run_python(pp, self.x, False, grdist=grdist)
        d = gc - gp
        self.assertLessEqual(float(np.sqrt(np.mean(d * d))), r8.GR_TOL)
        self.assertLessEqual(r8.rel_db(yc - yp, yp), r8.OUT_TOL)
        self.assertTrue(np.all(np.isfinite(yc)))

    def test_hysteresis(self):
        base = r8.base_model()
        self.check(dataclasses.replace(base, hysteresis_db=1.5))
        self.check(dataclasses.replace(base, hysteresis_db=4.0, stereo_link="independent"))

    def test_gr_distortion_on_and_off(self):
        base = r8.base_model()
        self.check(dataclasses.replace(base, gr_dist_enabled=True, **r8.GD))
        self.check(dataclasses.replace(base, gr_dist_enabled=False, **r8.GD))
        self.check(dataclasses.replace(base, gr_dist_enabled=False, **r8.GD), grdist=True)
        # the distortion is audible: on differs from off by far more than the parity limit
        on = r8.run_python(dataclasses.replace(base, gr_dist_enabled=True, **r8.GD), self.x, False)[0]
        off = r8.run_python(dataclasses.replace(base, gr_dist_enabled=False, **r8.GD), self.x, False)[0]
        self.assertGreater(r8.rel_db(on - off, off), -60.0)

    def test_runtime_toggle_in_the_core(self):
        p = dataclasses.replace(r8.base_model(), gr_dist_enabled=False, **r8.GD)
        yc, _ = r8.run_cpp(p, self.x, toggles=[(20000, 1), (60000, 0), (61000, 1), (100000, 0)])
        self.assertTrue(np.all(np.isfinite(yc)))
        self.assertLess(float(np.max(np.abs(yc))), 2.0)

    def test_all_four_links(self):
        base = r8.base_model()
        for link in ("max", "mean", "sum", "independent"):
            self.check(dataclasses.replace(base, stereo_link=link))
            self.check(base, link=link)          # chosen through the node parameter

    def test_generated_headers(self):
        base = rp.parametric(r8.base_model())
        cases = {"hyst_sum_gd": dataclasses.replace(base, hysteresis_db=2.0, stereo_link="sum",
                                                    gr_dist_enabled=True, **r8.GD),
                 "indep": dataclasses.replace(base, stereo_link="independent"),
                 "mean_hyst": dataclasses.replace(base, stereo_link="mean", hysteresis_db=1.0)}
        for tag, p in cases.items():
            for kind in ("cpp", "snex"):
                r = r8.header_check(p, self.x, kind, f"rev8_{tag}")
                self.assertLessEqual(r["gr_rms"], r8.GR_TOL, (tag, kind, r))
                self.assertLessEqual(r["gr_max"], 0.02, (tag, kind, r))
                self.assertLessEqual(r["out_db"], -55.0, (tag, kind, r))


if __name__ == "__main__":
    unittest.main()
