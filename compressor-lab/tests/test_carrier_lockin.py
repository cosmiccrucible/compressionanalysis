"""Per-carrier lock-in of the dynamics trace and the model the topology decision validates.

* ``opto_fit.build_trace`` reads every segment at its own carrier (the carrier cells of the dynamics
  probe sit at 100 Hz / 5 kHz, pilot rests and tails included) with that carrier's lock-in window and
  rested gain; a synthetic probe rendered through a known feed-forward model gives the same level and
  GR at every carrier, and the control-rate simulation of the true model agrees with the trace there,
* the trace cache carries a code token (and the project trace key holds it),
* ``wizard_engine._closed_loop_record`` validates the model that would ship: the memory model when the
  gate passes, the model built from the gate's plain fit when it fails.

unittest, numpy only. Needs about 10 s.
"""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from complens import opto_fit as of  # noqa: E402
from complens import wizard_engine as we  # noqa: E402
from complens.audio import read_wav  # noqa: E402
from complens.dynamics import analyze_dynamics  # noqa: E402
from complens.dynamics_probe import write_dynamics_probe  # noqa: E402
from complens.fit_dynamics import simulate_dynamics  # noqa: E402
from complens.model import CompressorParams, UniversalCompressor, sine_detector_offset_db  # noqa: E402
from test_finalize_behaviours import UNIT, render_through, short_dynamics_config  # noqa: E402


class CarrierTraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        cls.root = Path(cls.td.name)
        cls.truth = CompressorParams(**UNIT, release_mode="single")
        cls.wav, cls.man, _ = write_dynamics_probe(cls.root / "lib", short_dynamics_config(),
                                                   CompressorParams(**UNIT), markers=True)
        cls.rec = cls.root / "rec.wav"
        render_through(cls.truth, cls.wav, cls.rec)
        cls.ana = cls.root / "ana.json"
        cls.analysis = analyze_dynamics(cls.wav, cls.rec, cls.man)
        cls.ana.write_text(json.dumps(cls.analysis), encoding="utf-8")
        cls.tr = of.build_trace(cls.root, "syn", cls.root / "cache", dynamics_analysis=cls.ana,
                                probe_wav=cls.wav, recorded_wav=cls.rec, manifest_path=cls.man)
        x, sr = read_wav(cls.wav)
        _, ge = UniversalCompressor(cls.truth, sr, 1).process(x[:, :1].astype(np.float64), record_gr=True)
        off = int(round(cls.tr.t0_s * sr))
        step = sr // 1000
        cls.ge = ge[off:off + cls.tr.n * step:step, 0]          # the model's GR on the trace grid

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def bursts(self, cell_prefix: str):
        tr = self.tr
        for k in range(len(tr.seg_i0)):
            if tr.seg_kind[k] == "burst" and (tr.seg_cell[k] or "").startswith(cell_prefix) \
                    and int(tr.seg_n[k]) >= 250:
                yield k, slice(int(tr.seg_i0[k] + tr.seg_n[k] - 100), int(tr.seg_i0[k] + tr.seg_n[k]))

    def test_probe_has_the_carrier_cells_and_g0(self):
        self.assertEqual(sorted(set(self.tr.carr.tolist())), [100.0, 1000.0, 5000.0])
        self.assertEqual(sorted(self.analysis["g0"]), ["100", "1000", "5000"])

    def test_level_and_gr_at_every_carrier(self):
        tr = self.tr
        seen = set()
        for cell in ("matrix_d12", "carrier_100hz", "carrier_5000hz"):
            for k, sl in self.bursts(cell):
                c = float(tr.carr[sl.start])
                seen.add(c)
                lvl = np.nanmedian(tr.level_db[sl]) - tr.seg_level[k]     # peak domain, same at every carrier
                self.assertLess(abs(lvl), 0.5, (cell, c, lvl))
                self.assertFalse(np.isnan(tr.gr[sl]).any(), (cell, c, "NaN GR"))
                self.assertLess(abs(np.median(tr.gr[sl]) - np.median(self.ge[sl])), 0.3, (cell, c))
        self.assertEqual(seen, {100.0, 1000.0, 5000.0})

    def test_no_nan_in_the_carrier_cells_and_levels_agree_with_1khz(self):
        tr = self.tr
        for c in (100.0, 5000.0):
            idx = tr.train_idx[tr.carr[tr.train_idx] == c]
            self.assertGreater(idx.size, 1000)
            self.assertTrue(np.all(np.isfinite(tr.gr[idx])))
        # the same played level reads the same at 100 Hz and 5 kHz as at 1 kHz
        ref = {}
        for c in (100.0, 1000.0, 5000.0):
            m = (tr.carr == c) & (tr.level_db > of.SILENCE_DB + 1)
            seg = tr.seg_of[m]
            d = tr.level_db[m] - tr.seg_level[seg]
            ref[c] = float(np.nanpercentile(np.abs(d), 90))
        self.assertLess(max(ref.values()), 0.5, ref)

    def test_control_rate_simulation_agrees_with_the_trace_at_every_carrier(self):
        tr = self.tr
        g = simulate_dynamics(tr.level_db.tolist(), self.truth, 1000.0,
                              level_offset_db=sine_detector_offset_db(self.truth, 48000))
        ok = np.zeros(tr.n, dtype=bool)
        ok[tr.train_idx] = True
        ok &= np.isfinite(tr.gr) & (tr.level_db > of.SILENCE_DB + 1)
        for c in (100.0, 1000.0, 5000.0):
            m = ok & (tr.carr == c)
            self.assertGreater(int(m.sum()), 1000, c)
            e = (g - tr.gr)[m]
            self.assertLess(float(np.sqrt(np.mean(e * e))), 0.15, (c, "rms"))

    def test_missing_g0_leaves_gr_nan_at_that_carrier(self):
        ana = json.loads(self.ana.read_text(encoding="utf-8"))
        del ana["g0"]["5000"]
        p = self.root / "ana_no5k.json"
        p.write_text(json.dumps(ana), encoding="utf-8")
        tr = of.build_trace(self.root, "no5k", None, dynamics_analysis=p, probe_wav=self.wav,
                            recorded_wav=self.rec, manifest_path=self.man)
        m = tr.carr == 5000.0
        self.assertTrue(np.all(np.isnan(tr.gr[m])))
        self.assertTrue(np.any(np.isfinite(tr.gr[tr.carr == 1000.0])))
        self.assertGreater(float(np.nanmedian(tr.level_db[m & (tr.level_db > of.SILENCE_DB + 1)])), -60.0)

    def test_old_cache_without_the_code_token_rebuilds(self):
        cache = self.root / "cache2"
        kw = dict(dynamics_analysis=self.ana, probe_wav=self.wav, recorded_wav=self.rec, manifest_path=self.man)
        of.build_trace(self.root, "c", cache, **kw)
        f = cache / "trace_c.npz"
        z = np.load(f)
        bad = np.full_like(z["gr"], 7.0)
        np.savez_compressed(f, gr=bad, level=z["level"], g0=z["g0"])         # a legacy single-carrier cache
        tr = of.build_trace(self.root, "c", cache, **kw)
        self.assertFalse(np.any(tr.gr[np.isfinite(tr.gr)] == 7.0))
        z = np.load(f)
        self.assertEqual(str(z["code"]), of.TRACE_CODE)
        # a current cache is reused
        np.savez_compressed(f, gr=bad, level=z["level"], g0=z["g0"], code=of.TRACE_CODE, g0sig=z["g0sig"])
        tr = of.build_trace(self.root, "c", cache, **kw)
        self.assertTrue(np.all(tr.gr[np.isfinite(tr.gr)] == 7.0))

    def test_project_trace_key_holds_the_code(self):
        from complens import opto_torch as ot
        d = self.root / "takekey"
        d.mkdir()
        (d / "recorded.wav").write_bytes(b"x" * 10)
        k0 = ot.trace_cache_key(d, self.man, self.ana)
        self.assertNotEqual(k0, ot.trace_cache_key(d, self.man, self.ana, of.TRACE_CODE))
        self.assertEqual(ot.trace_cache_key(d, self.man, self.ana, of.TRACE_CODE),
                         ot.trace_cache_key(d, self.man, self.ana, of.TRACE_CODE))


# ---------------------------------------------------------------------------
# the model the closed-loop validation scores
# ---------------------------------------------------------------------------

def _stub_rep(passed: bool) -> dict:
    memory = CompressorParams(threshold_db=-30.0, ratio=4.0, knee_db=4.0, attack_ms=2.0, release_mode="opto",
                              opto_weights=[0.6, 0.4], opto_charge_ms=[2.0, 80.0], opto_release_ms=[50.0, 900.0])
    good = {"objective_value": 0.5 if passed else 0.95, "t90_error": {"mean_abs_ln": 0.1}, "holdout_rmse_db": 0.1}
    plain = {"objective_value": 1.0, "t90_error": {"mean_abs_ln": 0.2}, "holdout_rmse_db": 0.1,
             "params": {"release_ms": 123.0, "attack_ms": 7.0, "release_lin_db_s": 0.0}}
    return {"model": memory, "recommended": "K2", "variants": {"K2": good}, "plain": {"single": plain}}


class ValidatedModelTests(unittest.TestCase):
    def run_record(self, rep):
        seen = {}
        of_stub = types.SimpleNamespace(closed_loop_validation=lambda m, tr, wav: seen.update(model=m) or
                                        {"rms_db": 0.1, "samples": 5})
        ot_stub = types.SimpleNamespace(
            of=of_stub,
            build_project_trace=lambda project, tid, scratch, topology: (None, None, {
                "cache_key": "abc", "topology": "feedforward", "probe_wav": "x.wav"}))
        with tempfile.TemporaryDirectory() as td:
            res = we._closed_loop_record(Path(td), "t1", rep, None, ot_stub, True, lambda m: None)
        return res, seen.get("model")

    def test_gate_failed_validates_the_plain_fit(self):
        rep = _stub_rep(False)
        self.assertFalse(we.gate_memory_fit(rep)["passed"])
        res, model = self.run_record(rep)
        self.assertEqual(res["validated"], "plain:single")
        self.assertEqual(model.release_mode, "single")
        self.assertEqual((model.release_ms, model.attack_ms), (123.0, 7.0))
        self.assertEqual(model.threshold_db, -30.0)           # the static part of the fitted model is kept
        from complens.model import _resolve_block
        self.assertEqual(model, _resolve_block(rep["model"], we._plain_block(rep["plain"]["single"]["params"])))

    def test_gate_passed_validates_the_memory_model(self):
        rep = _stub_rep(True)
        self.assertTrue(we.gate_memory_fit(rep)["passed"])
        res, model = self.run_record(rep)
        self.assertEqual(res["validated"], "memory")
        self.assertIs(model, rep["model"])

    def test_cache_key_follows_the_validated_model(self):
        self.assertTrue(we.CLOSED_LOOP_CODE.startswith("cl-plain"))
        a, _ = we.validation_model(_stub_rep(False))
        b, _ = we.validation_model(_stub_rep(True))
        self.assertNotEqual(we._model_sig(a), we._model_sig(b))


if __name__ == "__main__":
    unittest.main()
