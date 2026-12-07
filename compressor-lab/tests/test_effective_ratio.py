"""Effective (input-to-output) ratio of a fitted static curve.

A feedback gain computer's ratio acts on the output inside the loop, so the curve's own slope is far
shallower; the report headlines the effective ratio and names the internal one. unittest, numpy only.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from complens.fit import _predict_static, effective_ratio, effective_ratio_of, fit_static_curve  # noqa: E402
from complens.report import _ratio_text  # noqa: E402


class EffectiveRatioTest(unittest.TestCase):
    def test_feedforward_is_the_ratio(self):
        for knee in (0.0, 6.0, 12.0):
            self.assertAlmostEqual(effective_ratio_of("feedforward", -30, 4.0, knee, 0, 0, -60, 0), 4.0, places=2)

    def test_feedback_loop(self):
        # plain loop: overall slope 1 / (1 + (1 - 1/R))
        for r in (2.0, 4.0, 10.0):
            k = 1.0 - 1.0 / r
            self.assertAlmostEqual(effective_ratio_of("feedback", -30, r, 0, 0, 0, -60, 0), 1.0 + k, places=2)
        self.assertLess(effective_ratio_of("feedback", -30, 1000.0, 0, 0, 0, -60, 0), 2.0)

    def test_none_without_compression(self):
        self.assertIsNone(effective_ratio_of("feedforward", -10, 4.0, 0, 0, 0, -60, -20))
        self.assertIsNone(effective_ratio_of("feedforward", -30, 1.0, 0, 0, 0, -60, 0))

    def test_fit_records_it_and_old_fits_recompute(self):
        x = np.arange(-60.0, 0.1, 1.5)
        y = _predict_static(x, "feedforward", -30.0, 4.0, 6.0, 0.0)
        for topo in ("feedforward", "feedback"):
            f = fit_static_curve(x, y, topo)
            self.assertIsNotNone(f["effective_ratio"])
            old = dict(f)
            old.pop("effective_ratio")
            self.assertAlmostEqual(effective_ratio(old), f["effective_ratio"], places=3)
        ff = fit_static_curve(x, y, "feedforward")
        self.assertAlmostEqual(ff["effective_ratio"], 4.0, delta=0.2)

    def test_report_text(self):
        x = np.arange(-60.0, 0.1, 1.5)
        y = _predict_static(x, "feedback", -34.0, 85.3, 2.0, 1.4, auto_makeup=-0.4)
        fb = fit_static_curve(x, y, "feedback")
        res = {"summary": {"ratio": 1.5, "topology": "feedback"}, "static": {"best": fb}}
        text, note = _ratio_text(res, 2)
        self.assertEqual(text, f"{fb['effective_ratio']:.2f} : 1")
        self.assertIn(f"{fb['ratio']:.2f} : 1", note)
        self.assertLess(fb["effective_ratio"], 5.0)
        ff = fit_static_curve(x, y, "feedforward")
        text, note = _ratio_text({"summary": {"ratio": 1.5}, "static": {"best": ff}}, 2)
        self.assertEqual(text, f"{ff['effective_ratio']:.2f} : 1")
        self.assertNotIn("feedback", note)


if __name__ == "__main__":
    unittest.main()
