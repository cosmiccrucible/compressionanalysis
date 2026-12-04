"""GR distortion fit (Revision 8): recovery of k2 / k3 of the contract from a synthetic unit's
distortion-probe analysis (with and without a bypass take), the enabled criteria on clean, noisy and
quadrature-phase units, the CLI. The model has no GR distortion yet (another executor adds it), so the
unit is a local reference of the contract formulas: c2 = a*G + b*G^2, d = c2 v^2 + c3 v^3, v = g x.
unittest, numpy only."""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from complens import gr_distortion_fit as gf  # noqa: E402
from complens.audio import read_wav, write_wav  # noqa: E402
from complens.cli import main as cli_main  # noqa: E402
from complens.distortion_probe import (DistortionConfig, analyze_distortion, build_distortion_probe,  # noqa: E402
                                       save_distortion, write_distortion_probe)
from complens.model import CompressorParams, UniversalCompressor, save_params  # noqa: E402

SR = 48000
LAT = 53
REF = CompressorParams(threshold_db=-29.0, ratio=6.5, knee_db=0.0, detector="peak",
                       release_ms=100.0, release_mode="single")
K2 = [0.004, 0.0003]
K3 = [0.03, -0.0005]
A2, A3, O2, O3 = 2e-3, 2e-3, 2e-3, 3e-3          # fixed circuit (input and output stage)
NOISE_DB = -100.0                                # noise floor of the recordings (dBFS rms)


def run_cli(*argv: str) -> int:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return cli_main(list(argv))


def _rot(x: np.ndarray, phi: float) -> np.ndarray:
    """Re(e^{j phi} analytic(x)): shifts the phase of every component by phi."""
    n = x.size
    spec = np.fft.fft(x)
    h = np.zeros(n)
    h[0] = 1.0
    h[1:(n + 1) // 2] = 2.0
    if n % 2 == 0:
        h[n // 2] = 1.0
    return np.real(np.exp(1j * phi) * np.fft.ifft(spec * h))


def gr_signal(man: dict, n: int) -> np.ndarray:
    """True GR (dB) per sample: the probe's predicted GR above the pedestal of the first step."""
    g = np.zeros(n)
    ped = {}
    for s in man["segments"]:
        if s["kind"] == "stair_step" and s["step_index"] == 0:
            ped[s["carrier_index"]] = s["predicted_gr_db"]
    for s in man["segments"]:
        if s["kind"] != "stair_step":
            continue
        a = int(round(s["start"] * SR))
        b = int(round((s["start"] + s["duration"]) * SR))
        g[a:b] = max(s["predicted_gr_db"] - ped[s["carrier_index"]], 0.0)
    return g


def unit(audio: np.ndarray, man: dict, k2=K2, k3=K3, circuit: str = "both", bypass: bool = False,
         noise_db: float | None = NOISE_DB, phase: float = 0.0, seed: int = 0) -> np.ndarray:
    """The Revision 8 gain cell around a fixed circuit; ``bypass``: compressor switched out.
    ``circuit``: "none", "input" (a stage before the gain cell) or "both" (and an output stage)."""
    x = audio[:, 0]
    g_db = np.zeros(x.size) if bypass else gr_signal(man, x.size)
    u = x + A2 * x ** 2 + A3 * x ** 3 if circuit != "none" else x
    v = u * 10.0 ** (-g_db / 20.0)
    c2 = k2[0] * g_db + k2[1] * g_db ** 2
    c3 = k3[0] * g_db + k3[1] * g_db ** 2
    d = c2 * v ** 2 + c3 * v ** 3
    if phase and not bypass:
        d = _rot(d, phase)
    y = v + d
    if circuit == "both":
        y = y + O2 * y ** 2 + O3 * y ** 3
    out = np.zeros_like(y)
    out[LAT:] = y[:y.size - LAT]
    if noise_db is not None:
        out += np.random.default_rng(seed).normal(0.0, 10 ** (noise_db / 20), out.shape)
    return out[:, None]


class Fixture:
    """Probe on disk plus helpers to analyse a rendered take."""

    def __init__(self, td: str):
        self.dir = Path(td)
        self.wav, self.js, self.man = write_distortion_probe(td, REF, markers=True)
        self.audio = np.zeros((int(round(self.man["duration"] * SR)), 1))
        from complens.audio import read_wav
        self.audio = read_wav(self.wav)[0]

    def take(self, name: str, y: np.ndarray) -> Path:
        p = self.dir / f"{name}.wav"
        write_wav(p, y, SR)
        return p

    def analyze(self, y: np.ndarray, y_bypass: np.ndarray | None = None) -> dict:
        rec = self.take("rec", y)
        byp = None if y_bypass is None else self.take("byp", y_bypass)
        return analyze_distortion(self.wav, rec, self.js, byp)


def truth_error(fit: dict) -> tuple[float, float]:
    """Largest |predicted - true| of the GR-element harmonics (H2, H3) over the active steps, as a
    fraction of the largest true value, with the true k2 / k3 at each step's G and A."""
    e2, e3, m2, m3 = [], [], [], []
    for s in fit["steps"]:
        if s["gr_db"] < gf.G_MIN_DB:
            continue
        g, a = s["gr_db"], s["amp"]
        t2 = (K2[0] * g + K2[1] * g * g) * a / 2.0
        t3 = (K3[0] * g + K3[1] * g * g) * a * a / 4.0
        e2.append(abs(s["h2_pred"] - t2))
        e3.append(abs(s["h3_pred"] - t3))
        m2.append(abs(t2))
        m3.append(abs(t3))
    return max(e2) / max(m2), max(e3) / max(m3)


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        cls.fx = Fixture(cls._td.name)
        a, m = cls.fx.audio, cls.fx.man
        cls.res = {}
        for circ in ("none", "input", "both"):
            cls.res[circ] = cls.fx.analyze(unit(a, m, circuit=circ, seed=1),
                                           unit(a, m, circuit=circ, bypass=True, seed=2))
        cls.res_m2 = {c: cls.fx.analyze(unit(a, m, circuit=c, seed=3)) for c in ("none", "input")}

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def check_coefficients(self, fit: dict, tol: float = 0.10):
        self.assertTrue(fit["enabled"], fit["reasons"])
        for name, truth, got in (("k2", K2, fit["k2"]), ("k3", K3, fit["k3"])):
            for i in (0, 1):
                self.assertAlmostEqual(got[i] / truth[i], 1.0, delta=tol,
                                       msg=f"{name}[{i}] fitted {got[i]:.5f} true {truth[i]:.5f}")
        self.assertGreater(fit["explained"], 0.95)
        self.assertLess(fit["quad_ratio"], 0.2)
        self.assertEqual(fit["model_fields"]["gr_dist_k2"], fit["k2"])
        self.assertTrue(fit["model_fields"]["gr_dist_enabled"])

    def report(self, tag: str, fit: dict):
        e2, e3 = truth_error(fit)
        print(f"{tag:<28} k2 {[round(v, 5) for v in fit['k2']]} (true {K2}) k3 "
              f"{[round(v, 5) for v in fit['k3']]} (true {K3}) explained {fit['explained']:.4f} "
              f"quad {fit['quad_ratio']:.3f} | H2 / H3 curve error {e2 * 100:.1f} / {e3 * 100:.1f} % of peak")

    def test_recovers_with_bypass_take(self):
        for circ in ("none", "input"):
            fit = gf.gr_distortion_fit(self.res[circ], REF)
            self.assertEqual(fit["method"], "m1_in")
            self.report(f"m1_in, circuit {circ}", fit)
            self.check_coefficients(fit)
        # an output stage the model does not have: seen through the changing gain it makes the input-
        # and output-referenced H3 disagree (about 0.28; an input stage alone gives H2 0.065 / H3 0.10),
        # so the gain cell's H3 cannot be separated and is set to zero; H2 stays within 10 %
        fit = gf.gr_distortion_fit(self.res["both"], REF)
        self.report("m1_in, circuit both", fit)
        self.assertTrue(fit["enabled"], fit["reasons"])
        self.assertEqual(fit["harmonics_off"], ["H3"])
        self.assertGreater(fit["spread_h3"], gf.SPREAD_MAX)
        self.assertEqual(fit["k3"], [0.0, 0.0])
        self.assertEqual(fit["model_fields"]["gr_dist_k3"], [0.0, 0.0])
        self.assertAlmostEqual(fit["k2"][0] / K2[0], 1.0, delta=0.10)
        self.assertEqual(fit["model_fields"]["gr_dist_k2"], fit["k2"])

    def test_recovers_without_bypass_take(self):
        self.assertIsNone(self.res_m2["none"]["bypass"])
        fit = gf.gr_distortion_fit(self.res_m2["none"], REF)
        self.assertEqual(fit["method"], "m2")
        self.report("m2, circuit none", fit)
        self.check_coefficients(fit)
        # a mild input stage (H2 about 5e-5 of the fundamental below the threshold, under the
        # circuit-distortion floor of 1e-4): the single-take circuit term is an extrapolation, the
        # coefficients carry its error, the harmonic curves stay close
        fit = gf.gr_distortion_fit(self.res_m2["input"], REF)
        self.report("m2, circuit input stage", fit)
        self.assertFalse(fit["circuit_distortion"]["present"])
        self.assertTrue(fit["enabled"])
        self.assertLess(max(truth_error(fit)), 0.20)
        self.assertAlmostEqual(fit["k2"][0] / K2[0], 1.0, delta=0.10)
        self.assertAlmostEqual(fit["k3"][0] / K3[0], 1.0, delta=0.10)

    def test_method_choice_and_pooled_vs_single_carrier(self):
        fit = gf.gr_distortion_fit(self.res["input"], REF, method="m2")
        self.assertEqual(fit["method"], "m2")
        self.assertTrue(fit["enabled"])
        one = gf.gr_distortion_fit(self.res["input"], REF, carriers=[1000.0])
        self.assertEqual(one["carriers_hz"], [1000.0])
        self.check_coefficients(one)
        self.assertEqual(sorted(gf.gr_distortion_fit(self.res["input"], REF)["per_carrier"]),
                         ["100", "1000"])
        with self.assertRaises(ValueError):
            gf.gr_distortion_fit(self.res["input"], REF, method="m3")

    def test_per_step_measured_vs_predicted(self):
        fit = gf.gr_distortion_fit(self.res["none"], REF)
        steps = [s for s in fit["steps"] if s["gr_db"] >= gf.G_MIN_DB]
        self.assertGreater(len(steps), 10)
        for s in steps:
            self.assertAlmostEqual(s["h2_pred"], s["h2_meas"], delta=max(0.05 * abs(s["h2_pred"]), 5e-5))
            self.assertAlmostEqual(s["h3_pred"], s["h3_meas"], delta=max(0.05 * abs(s["h3_pred"]), 5e-5))
        # the contract's formulas: H2 = c2 A / 2, H3 = c3 A^2 / 4 for the coefficients fitted
        s = max(steps, key=lambda r: r["gr_db"])
        c2 = fit["k2"][0] * s["gr_db"] + fit["k2"][1] * s["gr_db"] ** 2
        c3 = fit["k3"][0] * s["gr_db"] + fit["k3"][1] * s["gr_db"] ** 2
        self.assertAlmostEqual(s["h2_pred"], c2 * s["amp"] / 2.0, places=9)
        self.assertAlmostEqual(s["h3_pred"], c3 * s["amp"] ** 2 / 4.0, places=9)

    def test_json_round_trip_and_cli(self):
        with tempfile.TemporaryDirectory() as td:
            save_distortion(self.res["input"], td)
            mp = Path(td) / "model.json"
            save_params(REF, mp)
            self.assertEqual(run_cli("fit-gr-distortion", str(Path(td) / "distortion.json"),
                                     "--model", str(mp), "--out", str(Path(td) / "fit")), 0)
            j = json.loads((Path(td) / "fit" / "gr_distortion_fit.json").read_text())
            self.assertTrue(j["enabled"])
            self.assertAlmostEqual(j["k2"][0] / K2[0], 1.0, delta=0.1)
            self.assertEqual(j["model_fields"]["gr_dist_dc_hz"], 5.0)
            self.assertEqual(run_cli("fit-gr-distortion", str(mp), "--model", str(mp),
                                     "--out", str(Path(td) / "x")), 2)        # not a distortion.json
            # a reference render that fails is an error by default; --no-reference is the explicit way out
            broken = dict(self.res["input"])
            broken["probe"] = str(Path(td) / "missing" / "probe.wav")
            (Path(td) / "broken").mkdir()
            (Path(td) / "broken" / "distortion.json").write_text(json.dumps(broken), encoding="utf-8")
            err = io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                rc = cli_main(["fit-gr-distortion", str(Path(td) / "broken" / "distortion.json"),
                               "--model", str(mp), "--out", str(Path(td) / "b1")])
            self.assertEqual(rc, 2)
            self.assertIn("reference render failed", err.getvalue())
            self.assertIn("--no-reference", err.getvalue())
            self.assertFalse((Path(td) / "b1" / "gr_distortion_fit.json").exists())
            self.assertEqual(run_cli("fit-gr-distortion", str(Path(td) / "broken" / "distortion.json"),
                                     "--model", str(mp), "--no-reference", "--out", str(Path(td) / "b2")), 0)
            with self.assertRaises(SystemExit):                              # --model is required
                run_cli("fit-gr-distortion", str(Path(td) / "distortion.json"), "--out", str(Path(td) / "y"))


class DisabledTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        cls.fx = Fixture(cls._td.name)

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    CLEAN = dict(k2=[0.0, 0.0], k3=[0.0, 0.0])

    def assert_off(self, res: dict, methods=("auto", "m2"), why: str = ""):
        for method in methods:
            fit = gf.gr_distortion_fit(res, REF, method=method)
            self.assertFalse(fit["enabled"], f"{method}: {fit['reasons']}")
            self.assertEqual(fit["k2"], [0.0, 0.0])
            self.assertEqual(fit["k3"], [0.0, 0.0])
            self.assertEqual(fit["model_fields"]["gr_dist_k2"], [0.0, 0.0])
            self.assertEqual(fit["model_fields"]["gr_dist_k3"], [0.0, 0.0])
            self.assertFalse(fit["model_fields"]["gr_dist_enabled"])
            if why:
                self.assertTrue(any(why in r for r in fit["reasons"]), fit["reasons"])

    def test_clean_unit_is_off(self):
        a, m = self.fx.audio, self.fx.man
        self.assert_off(self.fx.analyze(unit(a, m, circuit="none", **self.CLEAN),
                                        unit(a, m, circuit="none", bypass=True)))
        self.assert_off(self.fx.analyze(unit(a, m, circuit="none", noise_db=None, **self.CLEAN)))  # noise-free

    def test_clean_gain_cell_with_circuit_distortion_is_off(self):
        """No GR distortion, but input / output stage distortion, a bypass take available."""
        a, m = self.fx.audio, self.fx.man
        byp = unit(a, m, circuit="input", bypass=True, seed=2)
        self.assert_off(self.fx.analyze(unit(a, m, circuit="input", seed=1, **self.CLEAN), byp))
        # an output stage seen through a changing gain looks like GR distortion to the input-stage
        # reference; the spread to the output-stage reference keeps it from being attributed
        byp = unit(a, m, circuit="both", bypass=True, seed=2)
        res = self.fx.analyze(unit(a, m, circuit="both", seed=1, **self.CLEAN), byp)
        self.assert_off(res, methods=("auto",))
        fit = gf.gr_distortion_fit(res, REF)
        self.assertTrue(any("noise floor" in r for r in fit["reasons"]), fit["reasons"])

    def test_noise_only_is_off(self):
        a, m = self.fx.audio, self.fx.man
        for noise_db in (-95.0, -80.0, -60.0):
            res = self.fx.analyze(unit(a, m, circuit="none", noise_db=noise_db, seed=1, **self.CLEAN),
                                  unit(a, m, circuit="none", bypass=True, noise_db=noise_db, seed=2))
            self.assert_off(res)

    def test_buried_in_noise_is_off(self):
        """Real coefficients, but the noise floor is above the harmonics."""
        a, m = self.fx.audio, self.fx.man
        res = self.fx.analyze(unit(a, m, circuit="none", noise_db=-28.0, seed=3))
        fit = gf.gr_distortion_fit(res, REF)
        self.assertFalse(fit["enabled"], fit["reasons"])

    def test_quadrature_distortion_is_off(self):
        a, m = self.fx.audio, self.fx.man
        res = self.fx.analyze(unit(a, m, circuit="input", phase=np.pi / 2),
                              unit(a, m, circuit="input", bypass=True))
        fit = gf.gr_distortion_fit(res, REF)
        self.assertFalse(fit["enabled"], fit["reasons"])
        self.assertTrue(any("quadrature" in r or "explains" in r for r in fit["reasons"]), fit["reasons"])
        self.assertGreater(fit["quad_ratio"], gf.QUAD_MAX)

    def test_no_usable_steps(self):
        fit = gf.gr_distortion_fit({"carriers": []}, REF)
        self.assertFalse(fit["enabled"])
        self.assertEqual(fit["model_fields"]["gr_dist_k3"], [0.0, 0.0])


class RealDspTests(unittest.TestCase):
    """Through the model's own gain-reduction distortion (UniversalCompressor, gr_dist_*): the
    pooled default recovers k2 / k3 once the reference model's harmonics (gain ripple) are
    subtracted; a clean model stays off at both carriers; a soft-knee model."""

    SR24 = 24000
    DIST = dict(gr_dist_enabled=True, gr_dist_k2=K2, gr_dist_k3=K3)

    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        cls.cache: dict[str, dict] = {}

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def real_model(self, **kw) -> CompressorParams:
        d = dict(threshold_db=-29.0, ratio=6.5, knee_db=0.0, detector="peak", attack_ms=1.0,
                 release_ms=1200.0, release_mode="single")
        d.update(kw)
        return CompressorParams(**d)

    def case(self, name: str, ref: CompressorParams, unit: CompressorParams,
             noise_db: float | None = None) -> dict:
        """Probe planned from ``ref``, a unit take and its bypass take analysed, the reference render.
        ``noise_db``: white noise (dBFS rms) added to the unit takes, as a real recording has."""
        if name in self.cache:
            return self.cache[name]
        td = Path(self._td.name) / name
        wav, js, man = write_distortion_probe(td, ref, DistortionConfig(sample_rate=self.SR24), markers=True)
        x = read_wav(wav)[0]
        byp = dataclasses.replace(unit, threshold_db=200.0, curve=[], knee_db=0.0)
        rng = np.random.default_rng(1)
        for n, m in (("rec", unit), ("byp", byp)):
            y = UniversalCompressor(m, self.SR24, 1).process(x[:, :1])[0]
            if noise_db is not None:
                y = y + rng.normal(0.0, 10 ** (noise_db / 20), y.shape)
            write_wav(td / f"{n}.wav", y, self.SR24)
        with_byp = analyze_distortion(wav, td / "rec.wav", js, td / "byp.wav", ref)
        single = analyze_distortion(wav, td / "rec.wav", js, None, ref)
        reference = gf.reference_analysis(with_byp, ref, td / "ref")
        self.cache[name] = {"bypass": with_byp, "single": single, "reference": reference}
        return self.cache[name]

    def within(self, fit: dict, tol: float = 0.10):
        self.assertTrue(fit["enabled"], fit["reasons"])
        for name, truth, got in (("k2", K2, fit["k2"]), ("k3", K3, fit["k3"])):
            for i in (0, 1):
                self.assertAlmostEqual(got[i] / truth[i], 1.0, delta=tol,
                                       msg=f"{name}[{i}] fitted {got[i]:.5f} true {truth[i]:.5f}")

    def test_pooled_default_recovers_k2_k3_with_the_reference_subtracted(self):
        ref = self.real_model()
        c = self.case("dist", ref, dataclasses.replace(ref, **self.DIST))
        for tag, dist in (("m1_in", c["bypass"]), ("m2", c["single"])):
            fit = gf.gr_distortion_fit(dist, ref, reference=c["reference"])
            self.assertEqual(fit["method"], tag if tag == "m2" else "m1_in")
            self.assertEqual(fit["carriers_hz"], [100.0, 1000.0])       # pooled
            self.assertTrue(fit["carrier_check"]["consistent"], fit["carrier_check"])
            self.assertFalse(fit.get("carrier_fallback"))
            self.assertTrue(fit["reference_subtracted"])
            print(f"real DSP {tag} pooled, reference subtracted: k2 {[round(v, 5) for v in fit['k2']]} "
                  f"k3 {[round(v, 5) for v in fit['k3']]} (true {K2} {K3}) carrier spread "
                  f"{fit['carrier_check']['max_relative_spread']:.3f}")
            self.within(fit)

    def test_without_the_reference_the_carriers_disagree_and_fall_back(self):
        ref = self.real_model()
        c = self.case("dist", ref, dataclasses.replace(ref, **self.DIST))
        fit = gf.gr_distortion_fit(c["bypass"], ref)                   # no reference subtraction
        print("real DSP without reference:", fit["carrier_check"]["max_relative_spread"],
              fit.get("carrier_fallback"), fit["carriers_hz"], [round(v, 5) for v in fit["k3"]])
        self.assertFalse(fit["reference_subtracted"])
        self.assertTrue(fit.get("carrier_fallback"))
        self.assertEqual(fit["carriers_hz"], [1000.0])
        self.assertTrue(any("carriers disagree" in w for w in fit["warnings"]), fit["warnings"])
        self.assertTrue(any("no reference" in w for w in fit["warnings"]), fit["warnings"])
        self.within(fit)

    def test_clean_model_is_off_at_both_carriers(self):
        ref = self.real_model()
        c = self.case("clean", ref, ref)
        for use_ref in (True, False):
            for carriers in (None, [100.0], [1000.0]):
                fit = gf.gr_distortion_fit(c["bypass"], ref, carriers=carriers,
                                           reference=c["reference"] if use_ref else None)
                self.assertFalse(fit["enabled"], f"ref {use_ref} carriers {carriers}: {fit['reasons']}")
                self.assertEqual(fit["model_fields"]["gr_dist_k3"], [0.0, 0.0])
            fit = gf.gr_distortion_fit(c["single"], ref, reference=c["reference"] if use_ref else None)
            self.assertFalse(fit["enabled"], fit["reasons"])

    TABLE = [float(np.tanh(2.2 * v) / np.tanh(2.2)) for v in np.linspace(-1.0, 1.0, 33)]

    def test_clean_saturating_output_stage_is_off_single_take_and_bypass(self):
        """A clean unit whose output stage saturates (the reference is exact): the reference render
        carries the unit's noise floor, so the single take's noise-weighted circuit extrapolation
        cancels; off with and without a bypass take, pooled and per carrier."""
        for label, kw in (("tanh", dict(output_stage="tanh", output_drive=2.0)),
                          ("table", dict(output_stage="table", output_table=self.TABLE,
                                         output_table_range=1.0))):
            ref = self.real_model(**kw)
            c = self.case(f"clean_{label}", ref, ref, noise_db=-100.0)
            self.assertTrue(c["reference"]["carriers"][1]["noise"], "the reference carries a noise floor")
            for tag in ("bypass", "single"):
                for carriers in (None, [100.0], [1000.0]):
                    fit = gf.gr_distortion_fit(c[tag], ref, carriers=carriers, reference=c["reference"])
                    print(f"clean {label} {tag} carriers {carriers}: enabled {fit['enabled']} k3 "
                          f"{[round(v, 5) for v in fit['fit_k3']]} warnings {fit['warnings']}")
                    self.assertFalse(fit["enabled"], f"{label} {tag} {carriers}: {fit['reasons']}")
                    self.assertEqual(fit["model_fields"]["gr_dist_k3"], [0.0, 0.0])
                    if carriers is None:
                        self.assertFalse(fit.get("carrier_fallback"), fit["warnings"])
                        self.assertFalse(any("disagree" in w for w in fit["warnings"]), fit["warnings"])

    def test_real_k2_k3_still_recovered_with_a_saturating_stage_and_noise(self):
        ref = self.real_model(output_stage="tanh", output_drive=2.0)
        c = self.case("dist_tanh", ref, dataclasses.replace(ref, **self.DIST), noise_db=-100.0)
        fit = gf.gr_distortion_fit(c["bypass"], ref, reference=c["reference"])
        print("real DSP tanh stage, noise: k2", [round(v, 5) for v in fit["k2"]], "k3",
              [round(v, 5) for v in fit["k3"]])
        self.assertTrue(fit["enabled"], fit["reasons"])
        for got, truth in ((fit["k2"][0], K2[0]), (fit["k3"][0], K3[0])):
            self.assertAlmostEqual(got / truth, 1.0, delta=0.10)
        # and without the saturating stage, with a quieter noise floor (-115 dBFS; at -100 the second-order
        # k3[1] is noise limited): all four coefficients within 10 %
        ref = self.real_model()
        c = self.case("dist_noise", ref, dataclasses.replace(ref, **self.DIST), noise_db=-115.0)
        for tag in ("bypass", "single"):
            self.within(gf.gr_distortion_fit(c[tag], ref, reference=c["reference"]))

    def test_output_stage_misfit_is_off(self):
        """The reference model's output stage is only approximately right (drive 1.5 or none against a
        drive-2 unit): the single take is refused (circuit distortion); with a bypass take the m1_in /
        m1_out disagreement in H3 (a tanh stage makes odd harmonics only) sets H3 to zero, so a clean
        unit stays off and a unit with real GR distortion keeps only its H2 (k2 within 10 %)."""
        unit = self.real_model(output_stage="tanh", output_drive=2.0)
        for label, ref in (("drive 1.9", self.real_model(output_stage="tanh", output_drive=1.9)),
                           ("drive 1.5", self.real_model(output_stage="tanh", output_drive=1.5)),
                           ("no stage", self.real_model())):
            for gd in (False, True):
                u = dataclasses.replace(unit, **self.DIST) if gd else unit
                c = self.case(f"misfit_{label}_{gd}", ref, u, noise_db=-100.0)
                single = gf.gr_distortion_fit(c["single"], ref, reference=c["reference"])
                self.assertFalse(single["enabled"], f"{label} gd {gd} single: {single['reasons']}")
                self.assertTrue(single["circuit_distortion"]["present"])
                byp = gf.gr_distortion_fit(c["bypass"], ref, reference=c["reference"])
                print(f"misfit {label} gd {gd}: single off; bypass enabled {byp['enabled']} "
                      f"spread H2 {byp['spread_h2']:.3f} H3 {byp['spread_h3']:.3f} off {byp['harmonics_off']}")
                self.assertEqual(byp["model_fields"]["gr_dist_k3"], [0.0, 0.0])
                if gd:
                    self.assertTrue(byp["enabled"], f"{label} bypass: {byp['reasons']}")
                    self.assertEqual(byp["harmonics_off"], ["H3"])
                    self.assertAlmostEqual(byp["k2"][0] / self.DIST["gr_dist_k2"][0], 1.0, delta=0.10)
                else:
                    self.assertFalse(byp["enabled"], f"{label} bypass: {byp['reasons']}")
                    self.assertFalse(any("referenced" in r for r in byp["reasons"]), byp["reasons"])

    def test_matched_noise_levels_follow_the_unit_floor(self):
        ref = self.real_model()
        c = self.case("dist_noise", ref, dataclasses.replace(ref, **self.DIST), noise_db=-115.0)
        for cu, cr in zip(c["single"]["carriers"], c["reference"]["carriers"]):
            self.assertAlmostEqual(cr["noise"]["rss_dbfs"], cu["noise"]["rss_dbfs"], delta=3.0)

    def test_carrier_check_skips_unresolved_carriers(self):
        ref = self.real_model()
        c = self.case("clean", ref, ref)
        rows, _ = gf.collect_points(c["bypass"], ref)
        chk = gf.carrier_check(rows)
        self.assertTrue(chk["consistent"])
        self.assertEqual(chk["max_relative_spread"], 0.0)

    def test_soft_knee_model_and_absolute_gr(self):
        ref = self.real_model(knee_db=12.0, ratio=4.0, threshold_db=-27.0)
        c = self.case("soft", ref, dataclasses.replace(ref, **self.DIST))
        fit = gf.gr_distortion_fit(c["bypass"], ref, reference=c["reference"])
        print("real DSP soft knee 12 dB: k2", [round(v, 5) for v in fit["k2"]], "k3",
              [round(v, 5) for v in fit["k3"]], "G rested", fit["g_rested_db"])
        self.within(fit)
        # the DSP's G is absolute, the analysis GR is relative to the rested gain: they differ by the
        # model's own GR at the rested steps, which is ~0 for a knee that is flat 30 dB below the threshold
        for v in fit["g_rested_db"].values():
            self.assertLess(abs(v), 0.05)
        # the fit's G (analysis GR + rested GR) agrees with the model's absolute GR on the probe levels
        for st in c["bypass"]["carriers"][1]["steps"]:
            if st["gr_db"] > 2.0:
                self.assertAlmostEqual(st["gr_db"], st["model_gr_db"], delta=0.3)

    def test_rested_gr_offset_enters_g(self):
        """A model whose GR is not flat at the first steps: G = relative GR + the model's rested GR."""
        ref = self.real_model(threshold_db=-20.0, ratio=4.0,
                              curve=[[-80.0, 2.0], [-30.0, 2.2], [-10.0, 3.0], [0.0, 5.0], [10.0, 10.0],
                                     [20.0, 18.0]])
        c = self.case("wide", ref, ref)
        fit = gf.gr_distortion_fit(c["bypass"], ref)
        g0 = list(fit["g_rested_db"].values())[0]
        self.assertGreater(g0, 1.5)
        rows, _ = gf.collect_points(c["bypass"], ref)
        rows0, _ = gf.collect_points(c["bypass"], None)
        for a, b in zip(rows, rows0):
            if b["freq_hz"] == 1000.0:
                self.assertAlmostEqual(a["gr_db"] - b["gr_db"], g0, delta=0.15)
                break


class ProbeSanity(unittest.TestCase):
    def test_distortion_probe_is_the_input(self):
        audio, man = build_distortion_probe(REF)
        self.assertLess(float(np.max(np.abs(audio))), 1.0)


if __name__ == "__main__":
    unittest.main()
