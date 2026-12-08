"""Parity of the optional numba kernel (complens/model_numba.py) with the Python loop.

The matrix covers every branch of UniversalCompressor._process_fast. Tests that need numba are
skipped when it is not installed; the fallback tests always run.
"""

import importlib
import importlib.util
import os
import sys
import unittest
import warnings
from contextlib import contextmanager

import numpy as np

from complens import model_numba
from complens.model import CompressorParams, UniversalCompressor

SR = 48000
HAVE_NUMBA = importlib.util.find_spec("numba") is not None
TOL = 1e-9


@contextmanager
def numba_env(value):
    old = os.environ.get("COMPLENS_NUMBA")
    if value is None:
        os.environ.pop("COMPLENS_NUMBA", None)
    else:
        os.environ["COMPLENS_NUMBA"] = value
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("COMPLENS_NUMBA", None)
        else:
            os.environ["COMPLENS_NUMBA"] = old


def probe(channels: int, seconds: float = 2.5, seed: int = 3) -> np.ndarray:
    """Sine bursts at several levels plus noise; channels differ in level and phase."""
    n = int(seconds * SR)
    t = np.arange(n) / SR
    levels_db = [-50.0, -30.0, -18.0, -8.0, -2.0, -14.0, -40.0]
    seg = n // len(levels_db)
    env = np.zeros(n)
    for i, db in enumerate(levels_db):
        env[i * seg:(i + 1) * seg] = 10.0 ** (db / 20.0)
    env[seg * len(levels_db):] = env[seg * len(levels_db) - 1]
    rng = np.random.default_rng(seed)
    cols = []
    for c in range(channels):
        sine = np.sin(2 * np.pi * (997.0 + 31 * c) * t + 0.7 * c)
        noise = 0.02 * rng.standard_normal(n)
        cols.append(env * (0.9 - 0.3 * c) * sine + noise * (1.0 + c))
    return np.stack(cols, axis=1)


CURVE = [[-6.0, 0.0], [0.0, 0.0], [6.0, 2.5], [12.0, 6.5], [24.0, 14.0]]
FILTERS = [{"kind": "highpass", "freq_hz": 120.0, "q": 0.707},
           {"kind": "peaking", "freq_hz": 3000.0, "q": 1.2, "gain_db": 4.0}]
OPTO2 = dict(release_mode="opto", opto_weights=[0.6, 0.4], opto_charge_ms=[8.0, 120.0],
             opto_release_ms=[60.0, 900.0], attack_ms=8.0)
OPTO3 = dict(release_mode="opto", opto_weights=[0.5, 0.3, 0.2], opto_charge_ms=[8.0, 60.0, 300.0],
             opto_release_ms=[50.0, 400.0, 2500.0], attack_ms=8.0)
BASE = dict(threshold_db=-24.0, ratio=4.0, knee_db=6.0, attack_ms=6.0, release_ms=120.0)
ANALOG = {"L": {"threshold_db": 0.7, "gr_scale": 1.03, "gain_db": 0.2, "attack_scale": 1.1,
                "release_scale": 0.93, "detector_scale": 1.05, "gr_dist_scale": 1.2,
                "drive_scale": 1.05, "hyst_scale": 1.1},
          "R": {"threshold_db": -0.5, "gr_scale": 0.97, "gain_db": -0.3, "attack_scale": 0.9,
                "release_scale": 1.08, "detector_scale": 0.96, "gr_dist_scale": 0.8,
                "drive_scale": 0.95, "hyst_scale": 0.9}}


def _case(name, ch_list=(1, 2), **kw):
    return (name, ch_list, {**BASE, **kw})


MATRIX = [
    _case("ff_peak_single"),
    _case("fb_peak_single", topology="feedback"),
    _case("ff_rms_single", detector="rms", rms_window_ms=15.0),
    _case("fb_rms_single", topology="feedback", detector="rms", rms_window_ms=15.0),
    _case("sidechain_output", sidechain_source="output"),
    _case("single_lin_hold", release_lin_db_s=40.0, hold_ms=30.0),
    _case("program", release_mode="program", release_taus_ms=[[0.0, 40.0], [6.0, 150.0], [16.0, 700.0]]),
    _case("program_one_point", release_mode="program", release_taus_ms=[[3.0, 90.0]]),
    _case("dual", release_mode="dual", release_fast_ms=30.0, release_slow_ms=600.0,
          release_fast_fraction=0.4, hold_ms=10.0),
    _case("auto", release_mode="auto", release_fast_ms=40.0, release_slow_ms=900.0,
          release_memory_ms=2000.0, release_auto_depth=0.9, release_auto_curve=1.3, hold_ms=5.0),
    _case("auto_fb", topology="feedback", release_mode="auto", release_fast_ms=40.0,
          release_slow_ms=900.0, release_memory_ms=2000.0, release_auto_depth=0.9),
    _case("opto2", **OPTO2),
    _case("opto3_fb", topology="feedback", **OPTO3),
    _case("opto_dose", opto_dose_k=0.8, **OPTO2),
    _case("opto_hysteresis", hysteresis_db=3.0, hysteresis_fitted=True, **OPTO2),
    _case("opto_memory_level_hist", opto_dose_k=0.5, opto_level_k=0.7, opto_hist_k=0.6, **OPTO3),
    _case("opto_hist_mid_creep", opto_dose_k=0.4, opto_hist_k=0.5, opto_hist_mid=True,
          opto_creep=0.15, **OPTO3),
    _case("opto_max_lin", opto_combine="max", opto_lin_db_s=25.0, **OPTO2),
    _case("opto_dose_lin_creep_fb", topology="feedback", opto_dose_k=0.6, opto_creep=0.2,
          opto_lin_db_s=10.0, **OPTO3),
    _case("link_max", stereo_link="max", hysteresis_db=2.5, hysteresis_fitted=True),
    _case("link_mean", stereo_link="mean"),
    _case("link_mean_hyst", stereo_link="mean", hysteresis_db=2.5, hysteresis_fitted=True),
    _case("link_sum", stereo_link="sum"),
    _case("link_sum_hyst", stereo_link="sum", hysteresis_db=2.5, hysteresis_fitted=True),
    _case("link_independent", stereo_link="independent"),
    _case("link_independent_hyst", stereo_link="independent", hysteresis_db=2.5,
          hysteresis_fitted=True),
    _case("stage_tanh", output_stage="tanh", output_drive=2.5, makeup_db=3.0),
    _case("stage_clip", output_stage="clip", clip_level=0.5, makeup_db=6.0),
    _case("stage_table", output_stage="table", output_table=[-1.0, -0.6, -0.1, 0.0, 0.1, 0.6, 1.0],
          output_table_range=0.8, makeup_db=2.0),
    _case("stage_table_short", output_stage="table", output_table=[0.5]),
    _case("auto_makeup_mix", auto_makeup=0.5, mix=0.7, input_gain_db=-3.0, output_gain_db=1.0),
    _case("measured_curve", curve=CURVE, ratio_ref=4.0, knee_ref=6.0, auto_makeup=0.8),
    _case("measured_curve_trim", curve=CURVE, ratio_ref=4.0, knee_ref=6.0, ratio=6.0, knee_db=12.0),
    _case("sidechain_filters", sidechain_filters=FILTERS),
    _case("sidechain_filters_fb_rms", sidechain_filters=FILTERS, topology="feedback",
          detector="rms"),
    _case("gr_dist", gr_dist_enabled=True, gr_dist_k2=[0.004, 0.0002], gr_dist_k3=[0.01, 0.0003],
          gr_dist_dc_hz=8.0, makeup_db=2.0, auto_makeup=0.3),
    _case("gr_dist_stage", gr_dist_enabled=True, gr_dist_k2=[0.004, 0.0], gr_dist_k3=[0.0, 0.0005],
          output_stage="tanh", output_drive=1.5),
    # Analogue Stereo is a 2-channel feature
    _case("analog_single", ch_list=(2,), analog_stereo=True, analog_offsets=ANALOG),
    _case("analog_fb_hyst", ch_list=(2,), analog_stereo=True, analog_offsets=ANALOG,
          topology="feedback", hysteresis_db=3.0, hysteresis_fitted=True),
    _case("analog_independent_rms", ch_list=(2,), analog_stereo=True, analog_offsets=ANALOG,
          stereo_link="independent", detector="rms"),
    _case("analog_mean_program", ch_list=(2,), analog_stereo=True, analog_offsets=ANALOG,
          stereo_link="mean", release_mode="program",
          release_taus_ms=[[0.0, 40.0], [6.0, 150.0], [16.0, 700.0]]),
    _case("analog_auto", ch_list=(2,), analog_stereo=True, analog_offsets=ANALOG,
          release_mode="auto", release_fast_ms=40.0, release_slow_ms=900.0,
          release_memory_ms=2000.0, release_auto_depth=0.9, hold_ms=5.0),
    _case("analog_dual", ch_list=(2,), analog_stereo=True, analog_offsets=ANALOG,
          release_mode="dual", release_fast_ms=30.0, release_slow_ms=600.0),
    _case("analog_opto_gd_tanh", ch_list=(2,), analog_stereo=True, analog_offsets=ANALOG,
          gr_dist_enabled=True, gr_dist_k2=[0.004, 0.0002], gr_dist_k3=[0.01, 0.0003],
          output_stage="tanh", output_drive=2.0, auto_makeup=0.4, opto_dose_k=0.5,
          opto_hist_k=0.4, **OPTO3),
]


def state_of(c: UniversalCompressor) -> dict:
    s = {"rms": c.rms_state, "det": c.det_state, "gr": c.gr, "gf": c.gr_fast, "gs": c.gr_slow,
         "mem": c.release_memory, "hold": c.hold, "fb": c.fb_state, "hy": c.hyst_level,
         "gd": c.gd_lp, "last": c.last_gr_db}
    s = {k: np.asarray(v, dtype=np.float64).copy() for k, v in s.items()}
    s["opto"] = np.asarray(c.opto_y, dtype=np.float64)
    s["z"] = np.asarray([[(f.z1, f.z2) for f in fl] for fl in c.filters], dtype=np.float64)
    s["hy_init"] = np.asarray([float(c.hyst_init)])
    return s


def render(params: CompressorParams, x: np.ndarray, numba_on: bool, chunks: int = 1):
    ch = x.shape[1]
    with numba_env(None if numba_on else "0"):
        c = UniversalCompressor(params, SR, ch)
        outs, grs = [], []
        for part in np.array_split(x, chunks, axis=0) if chunks > 1 else [x]:
            o, g = c.process(part, record_gr=True)
            outs.append(o)
            grs.append(g)
    return np.concatenate(outs), np.concatenate(grs), state_of(c)


def db(v):
    return 20.0 * np.log10(np.maximum(np.abs(v), 1e-3))


class ParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not HAVE_NUMBA:
            raise unittest.SkipTest("numba is not installed")
        cls.sig = {1: probe(1), 2: probe(2)}

    def assert_parity(self, name, params, ch):
        x = self.sig[ch]
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)    # a kernel failure must not hide
            o_n, g_n, s_n = render(params, x, True)
        self.assertFalse(model_numba._FAILED, f"{name}: numba kernel fell back")
        o_p, g_p, s_p = render(params, x, False)
        self.assertEqual(o_n.shape, o_p.shape)
        self.assertLessEqual(np.max(np.abs(o_n - o_p)), TOL, f"{name} ch{ch}: out (linear)")
        self.assertLessEqual(np.max(np.abs(g_n - g_p)), TOL, f"{name} ch{ch}: gr (dB)")
        # out in dB, floored at -60 dB: 1e-9 linear is at most 1e-6 dB above the floor
        self.assertLessEqual(np.max(np.abs(db(o_n) - db(o_p))), 1e-6, f"{name} ch{ch}: out (dB)")
        for k in s_p:
            np.testing.assert_allclose(s_n[k], s_p[k], rtol=0.0, atol=TOL,
                                       err_msg=f"{name} ch{ch}: state {k}")
        self.assertGreater(np.max(np.abs(g_p)), 0.5, f"{name}: the probe must compress")

    def test_matrix(self):
        for name, ch_list, kw in MATRIX:
            for ch in ch_list:
                with self.subTest(case=name, channels=ch):
                    self.assert_parity(name, CompressorParams(name=name, **kw), ch)

    def test_chunked_equals_single_call(self):
        pick = {"fb_rms_single", "program", "auto", "opto_hysteresis", "opto_dose_lin_creep_fb",
                "link_sum_hyst", "sidechain_filters_fb_rms", "gr_dist", "analog_opto_gd_tanh",
                "analog_auto"}
        for name, ch_list, kw in MATRIX:
            if name not in pick:
                continue
            for ch in ch_list:
                with self.subTest(case=name, channels=ch):
                    params = CompressorParams(name=name, **kw)
                    x = self.sig[ch]
                    o1, g1, s1 = render(params, x, True, chunks=1)
                    o2, g2, s2 = render(params, x, True, chunks=3)
                    self.assertLessEqual(np.max(np.abs(o1 - o2)), TOL)
                    self.assertLessEqual(np.max(np.abs(g1 - g2)), TOL)
                    for k in s1:
                        np.testing.assert_allclose(s2[k], s1[k], rtol=0.0, atol=TOL, err_msg=k)
                    # mixed: the kernel then the Python loop on the same instance
                    c = UniversalCompressor(params, SR, ch)
                    half = x.shape[0] // 2
                    with numba_env(None):
                        a, ga = c.process(x[:half], record_gr=True)
                    with numba_env("0"):
                        b, gb = c.process(x[half:], record_gr=True)
                    self.assertLessEqual(np.max(np.abs(np.concatenate([a, b]) - o1)), TOL)
                    self.assertLessEqual(np.max(np.abs(np.concatenate([ga, gb]) - g1)), TOL)

    def test_reset_returns_to_the_same_output(self):
        params = CompressorParams(name="r", **MATRIX[11][2])         # opto2
        x = self.sig[2]
        with numba_env(None):
            c = UniversalCompressor(params, SR, 2)
            first, _ = c.process(x)
            c.reset()
            second, _ = c.process(x)
        np.testing.assert_array_equal(first, second)

    def test_record_gr_flag_does_not_change_the_output(self):
        params = CompressorParams(name="r", **MATRIX[0][2])
        x = self.sig[2]
        with numba_env(None):
            a, ga = UniversalCompressor(params, SR, 2).process(x, record_gr=False)
            b, gb = UniversalCompressor(params, SR, 2).process(x, record_gr=True)
        self.assertIsNone(ga)
        self.assertIsNotNone(gb)
        np.testing.assert_array_equal(a, b)


class FallbackTests(unittest.TestCase):
    """Always run: the pure-Python loop is the contract when numba is off or fails."""

    def setUp(self):
        self.params = CompressorParams(name="fb", **MATRIX[0][2])
        self.x = probe(2, seconds=0.5)
        self._failed = model_numba._FAILED
        self._warned = model_numba._WARNED

    def tearDown(self):
        model_numba._FAILED = self._failed
        model_numba._WARNED = self._warned

    def test_env_zero_forces_the_python_path(self):
        calls = []
        orig = model_numba._get_kernel
        model_numba._get_kernel = lambda: calls.append(1) or orig()
        try:
            with numba_env("0"):
                self.assertFalse(model_numba.enabled())
                out, _ = UniversalCompressor(self.params, SR, 2).process(self.x)
        finally:
            model_numba._get_kernel = orig
        self.assertEqual(calls, [])
        self.assertTrue(np.all(np.isfinite(out)))

    @unittest.skipUnless(HAVE_NUMBA, "numba is not installed")
    def test_env_unset_uses_the_kernel(self):
        calls = []
        orig = model_numba._get_kernel
        model_numba._get_kernel = lambda: calls.append(1) or orig()
        try:
            with numba_env(None):
                self.assertTrue(model_numba.enabled())
                UniversalCompressor(self.params, SR, 2).process(self.x)
        finally:
            model_numba._get_kernel = orig
        self.assertEqual(calls, [1])

    def test_import_never_imports_numba_and_env_zero_never_does(self):
        import subprocess
        code = ("import sys, os; from complens import model_numba, model; "
                "assert 'numba' not in sys.modules; "
                "import numpy as np; p = model.CompressorParams(); "
                "o, _ = model.UniversalCompressor(p, 48000, 2).process(np.ones((100, 2)) * 0.5); "
                "print('numba' in sys.modules)")
        env = dict(os.environ, COMPLENS_NUMBA="0", PYTHONPATH=os.getcwd())
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "False")

    def test_unsupported_shapes_return_none_without_latching(self):
        orig = model_numba._gather

        def unsupported(*a, **k):
            raise model_numba._Unsupported("test")
        model_numba._gather = unsupported
        try:
            with numba_env(None), warnings.catch_warnings():
                warnings.simplefilter("error")
                self.assertIsNone(model_numba.try_process(
                    UniversalCompressor(self.params, SR, 2), self.x, False))
            self.assertEqual(model_numba._FAILED, self._failed)
        finally:
            model_numba._gather = orig

    @unittest.skipUnless(HAVE_NUMBA, "numba is not installed")
    def test_no_cache_locator_compiles_uncached_and_stays_on_the_kernel(self):
        from numba.core import caching
        if not hasattr(getattr(caching, "CacheImpl", None), "_locator_classes"):
            self.skipTest("numba internals changed (CacheImpl._locator_classes)")
        saved = list(caching.CacheImpl._locator_classes)
        saved_state = (model_numba._KERNEL, model_numba._CACHED)
        caching.CacheImpl._locator_classes[:] = []
        model_numba._KERNEL = None
        model_numba._FAILED = False
        model_numba._WARNED = False
        try:
            with numba_env(None), warnings.catch_warnings():
                warnings.simplefilter("error")
                res = model_numba.try_process(UniversalCompressor(self.params, SR, 2), self.x, True)
            self.assertIsNotNone(res, "fell back to Python instead of the uncached kernel")
            self.assertFalse(model_numba._FAILED)
            self.assertFalse(model_numba._CACHED)
        finally:
            caching.CacheImpl._locator_classes[:] = saved
            model_numba._compile(True)       # restore the cached kernel for the other tests
        with numba_env("0"):
            ref, _ = UniversalCompressor(self.params, SR, 2).process(self.x, record_gr=True)
        np.testing.assert_array_equal(res[0], ref)

    def test_simulated_import_failure_falls_back(self):
        saved = sys.modules.get("numba", "absent")
        sys.modules["numba"] = None                    # `import numba` now raises ImportError
        try:
            importlib.reload(model_numba)
            self.assertFalse(model_numba.available())
            self.assertFalse(model_numba.enabled())
            with numba_env(None):
                out, gr = UniversalCompressor(self.params, SR, 2).process(self.x, record_gr=True)
        finally:
            if saved == "absent":
                del sys.modules["numba"]
            else:
                sys.modules["numba"] = saved
            importlib.reload(model_numba)
        self.assertEqual(model_numba.available(), HAVE_NUMBA)
        with numba_env("0"):
            ref, ref_gr = UniversalCompressor(self.params, SR, 2).process(self.x, record_gr=True)
        np.testing.assert_array_equal(out, ref)
        np.testing.assert_array_equal(gr, ref_gr)

    @unittest.skipUnless(HAVE_NUMBA, "numba is not installed")
    def test_compile_failure_warns_once_and_latches(self):
        orig = model_numba._get_kernel

        def boom():
            raise RuntimeError("simulated compile failure")
        model_numba._get_kernel = boom
        model_numba._FAILED = False
        model_numba._WARNED = False
        try:
            with numba_env(None), warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                c = UniversalCompressor(self.params, SR, 2)
                a, _ = c.process(self.x[:1000])
                b, _ = c.process(self.x[1000:2000])
                d, _ = UniversalCompressor(self.params, SR, 2).process(self.x[:1000])
            msgs = [str(m.message) for m in w if "numba kernel failed" in str(m.message)]
            self.assertEqual(len(msgs), 1, msgs)
            self.assertTrue(model_numba._FAILED)
            self.assertFalse(model_numba.enabled())
        finally:
            model_numba._get_kernel = orig
        with numba_env("0"):
            ref, _ = UniversalCompressor(self.params, SR, 2).process(self.x[:1000])
        np.testing.assert_array_equal(a, ref)
        np.testing.assert_array_equal(d, ref)


if __name__ == "__main__":
    unittest.main()
