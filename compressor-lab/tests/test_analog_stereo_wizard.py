"""Revision 9, Analogue Stereo, wizard side: finalize writes the variant, the analog-stereo
command re-rolls it without refitting (one reference take, no memory fit, no validation)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from complens import wizard_engine as we  # noqa: E402
from complens.model import ANALOG_TERMS, load_params  # noqa: E402
from test_wizard_engine import add_take, quick_main_probe, run_cli  # noqa: E402  (helpers only)


def fit_params(path: Path) -> dict:
    return {k: v for k, v in json.loads(path.read_text(encoding="utf-8")).items()
            if not k.startswith("analog_")}


class ValidationTests(unittest.TestCase):
    def test_tolerance_is_clamped(self):
        self.assertEqual(we.analog_tolerance_value(None), 0.05)
        self.assertEqual(we.analog_tolerance_value(0.2), 0.05)
        self.assertEqual(we.analog_tolerance_value(0.0), 0.005)
        self.assertEqual(we.analog_tolerance_value(-1), 0.005)
        self.assertEqual(we.analog_tolerance_value(0.02), 0.02)
        for bad in (float("nan"), float("inf"), "x", True):
            with self.assertRaises(we.WizardError):
                we.analog_tolerance_value(bad)

    def test_seed_range(self):
        self.assertEqual(we.analog_seed_value(0), 0)
        self.assertEqual(we.analog_seed_value(2 ** 24 - 1), 2 ** 24 - 1)
        self.assertEqual(we.analog_seed_value(5.0), 5)
        for bad in (-1, 2 ** 24, 2 ** 40, 1.5, float("nan"), "7", None, True):
            with self.assertRaises(we.WizardError, msg=repr(bad)):
                we.analog_seed_value(bad)
        for _ in range(50):
            self.assertTrue(0 <= we.new_analog_seed() < 2 ** 24)
        self.assertNotEqual(we.new_analog_seed(avoid=3), 3)


class AnalogStereoWizardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        root = Path(cls.td.name)
        cls.proj = root / "project"
        cls.proj.mkdir()
        wav, man = quick_main_probe(root / "lib" / "main")
        base = {"release_behaviour": "fixed", "release_s": 0.1, "attack_ms": 1, "ratio": 4,
                "compressor": "in"}
        add_take(cls.proj, 1, "ref", "main", wav, man, base, reference=True)
        (cls.proj / "project.json").write_text(json.dumps(
            {"version": 1, "name": "t", "takes": {}, "analog_tolerance": 0.03,
             "questionnaire": {"unit": {"name": "Synthetic"}}}), encoding="utf-8")
        cls.fin = run_cli("finalize", "--project", str(cls.proj), "--no-validate", "--no-fit")
        cls.d = cls.proj / "deliverables"

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def pj(self) -> dict:
        return json.loads((self.proj / "project.json").read_text(encoding="utf-8"))

    def test_1_finalize_stores_seed_and_writes_variant(self):
        rc, text, res = self.fin
        self.assertEqual(rc, 0, text)
        pj = self.pj()
        seed = pj["analog_seed"]
        self.assertTrue(isinstance(seed, int) and 0 <= seed < 2 ** 24)
        self.assertEqual(pj["analog_tolerance"], 0.03)
        self.assertEqual(pj["questionnaire"]["unit"]["name"], "Synthetic")   # other keys intact
        m = load_params(self.d / "model.json")
        self.assertFalse(m.analog_stereo)                  # the switch default stays off
        self.assertEqual((m.analog_tolerance, m.analog_seed), (0.03, seed))
        self.assertEqual(set(m.analog_offsets), {"L", "R"})
        self.assertEqual(set(m.analog_offsets["L"]), set(ANALOG_TERMS))
        node = json.loads((self.d / "hise" / "universal_compressor.node.json").read_text())
        self.assertEqual(node["version"], 5)
        summ = json.loads((self.d / "summary.json").read_text())
        a = summ["analog_summary"]
        self.assertEqual((a["seed"], a["tolerance"]), (seed, 0.03))
        self.assertEqual(len(a["terms"]), 9)
        self.assertEqual(summ["deliverables"]["analog_summary"], a)
        self.assertEqual(res["analog_seed"], seed)

    def test_2_report_section(self):
        html = (self.d / "report.html").read_text(encoding="utf-8")
        self.assertEqual(html.count("<h2>Analogue stereo</h2>"), 1)
        self.assertIn("3.00 %", html)
        self.assertIn(str(self.pj()["analog_seed"]), html)
        self.assertIn("Threshold offset", html)
        self.assertIn(" dB</td>", html)
        self.assertIn(" %</td>", html)
        self.assertIn("off by default", html)
        self.assertIn("Analogue Stereo", html)
        self.assertLess(html.index("Analogue stereo"), html.index("<h2>Model</h2>"))

    def test_3_given_seed_is_reproducible(self):
        outs = []
        for _ in range(2):
            rc, text, res = run_cli("analog-stereo", "--project", str(self.proj), "--seed", "1234")
            self.assertEqual(rc, 0, text)
            self.assertEqual(res["seed"], 1234)
            outs.append(load_params(self.d / "model.json").analog_offsets)
        self.assertEqual(outs[0], outs[1])
        self.assertEqual(self.pj()["analog_seed"], 1234)
        # a project folder finalized again with that seed gives the same offsets
        rc, text, res = run_cli("finalize", "--project", str(self.proj), "--no-validate", "--no-fit")
        self.assertEqual(rc, 0, text)
        self.assertEqual(load_params(self.d / "model.json").analog_offsets, outs[0])
        self.assertEqual(self.pj()["analog_seed"], 1234)

    def test_4_reroll_changes_offsets_not_the_fit(self):
        run_cli("analog-stereo", "--project", str(self.proj), "--seed", "99")
        before_fit = fit_params(self.d / "model.json")
        before = load_params(self.d / "model.json")
        before_node = (self.d / "hise" / "universal_compressor.node.json").read_text()
        rc, text, res = run_cli("analog-stereo", "--project", str(self.proj), "--reroll")
        self.assertEqual(rc, 0, text)
        after = load_params(self.d / "model.json")
        self.assertNotEqual(after.analog_seed, 99)
        self.assertEqual(self.pj()["analog_seed"], after.analog_seed)
        self.assertEqual(res["seed"], after.analog_seed)
        self.assertNotEqual(after.analog_offsets, before.analog_offsets)
        self.assertEqual(fit_params(self.d / "model.json"), before_fit)       # no refit
        self.assertTrue(res["params_unchanged"] and res["export_ok"])
        self.assertNotEqual((self.d / "hise" / "universal_compressor.node.json").read_text(), before_node)
        for f in ("UniversalCompressor.h", "universal_compressor.h", "universal_compressor.xml",
                  "README.txt"):
            self.assertTrue((self.d / "hise" / f).exists(), f)
        html = (self.d / "report.html").read_text(encoding="utf-8")
        self.assertEqual(html.count("<h2>Analogue stereo</h2>"), 1)     # replaced, not duplicated
        self.assertIn(f"seed <b>{after.analog_seed}</b>", html)
        summ = json.loads((self.d / "summary.json").read_text())
        self.assertEqual(summ["analog_summary"]["seed"], after.analog_seed)
        self.assertTrue(summ["export"]["ok"])

    def test_5_tolerance_and_validation(self):
        rc, text, res = run_cli("analog-stereo", "--project", str(self.proj), "--tolerance", "0.5")
        self.assertEqual(rc, 0, text)
        self.assertEqual(res["tolerance"], 0.05)                     # clamped
        seed = load_params(self.d / "model.json").analog_seed
        rc, text, res = run_cli("analog-stereo", "--project", str(self.proj), "--tolerance", "0.01")
        self.assertEqual(rc, 0, text)
        m = load_params(self.d / "model.json")
        self.assertEqual((m.analog_tolerance, m.analog_seed), (0.01, seed))   # the seed is kept
        self.assertEqual(self.pj()["analog_tolerance"], 0.01)
        for bad in ("-1", str(2 ** 24), str(2 ** 31)):
            rc, text, res = run_cli("analog-stereo", "--project", str(self.proj), "--seed", bad)
            self.assertEqual(rc, 1, bad)
            self.assertFalse(res["ok"])
        self.assertEqual(load_params(self.d / "model.json").analog_seed, seed)

    def test_6_bad_project_seed_stops_finalize(self):
        pj = self.pj()
        pj["analog_seed"] = 2 ** 24
        (self.proj / "project.json").write_text(json.dumps(pj), encoding="utf-8")
        rc, text, res = run_cli("finalize", "--project", str(self.proj), "--no-validate", "--no-fit")
        self.assertEqual(rc, 1)
        self.assertIn("seed", res["error"])
        pj["analog_seed"] = 1234
        (self.proj / "project.json").write_text(json.dumps(pj), encoding="utf-8")

    def test_7_no_finalized_model(self):
        with tempfile.TemporaryDirectory() as td:
            rc, text, res = run_cli("analog-stereo", "--project", td, "--reroll")
            self.assertEqual(rc, 1)
            self.assertIn("finalize", res["error"])


if __name__ == "__main__":
    unittest.main()
