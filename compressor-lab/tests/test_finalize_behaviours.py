"""Tests for the wizard's release-behaviour integration (Revision 7, phase 3): the gate, the superset
model assembly (with fake fit results, no GPU), probe path re-rooting, the take / reference
resolution, the trace cache key, and finalize on a synthetic project (v3 node.json with the Release
selector, plus a small real fit that is skipped with COMPLENS_SKIP_FIT=1).
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from complens import wizard_engine as we  # noqa: E402
from complens.audio import read_wav, write_wav  # noqa: E402
from complens.cli import main as cli_main  # noqa: E402
from complens.model import (CompressorParams, UniversalCompressor, behaviour_params,  # noqa: E402
                            validate_release_behaviours)

SR = 48000


# ---------------------------------------------------------------------------
# fake fit results
# ---------------------------------------------------------------------------

def fake_variant(obj: float, t90: float, hold: float, n_params: int = 9, bic: float = 0.0,
                 flags: list | None = None) -> dict:
    return {"objective_value": obj, "t90_error": {"mean_abs_ln": t90, "max_abs_ln": t90 * 2, "n": 8},
            "holdout_rmse_db": hold, "n_params": n_params, "bic": bic, "flags": flags or [],
            "params": {"attack_ms": 12.0, "release_ms": 150.0, "release_lin_db_s": 0.0}, "seconds": 5.0}


def opto_model(form: str = "sum") -> CompressorParams:
    if form == "max":
        return CompressorParams(name="m", attack_ms=3.0, release_mode="opto", opto_combine="max",
                                opto_weights=[1.0, 0.9], opto_charge_ms=[3.0, 500.0],
                                opto_release_ms=[50.0, 3000.0])
    return CompressorParams(name="m", attack_ms=8.0, release_mode="opto", opto_weights=[0.7, 0.2, 0.1],
                            opto_charge_ms=[8.0, 100.0, 2000.0], opto_release_ms=[30.0, 700.0, 4000.0],
                            opto_dose_k=3.0)


def fake_rep(form: str = "sum", mem=(0.5, 0.2, 0.9), plain=(1.0, 0.5, 1.0), name: str = "opto K=3 +dose",
             flags: list | None = None, joint: bool = False) -> dict:
    v = fake_variant(*mem, flags=flags)
    v["joint"] = joint
    cells = [{"cell": "m1", "group": "matrix", "burst_ms": 50, "level_db": -24.0, "t90_meas_ms": 100.0,
              "t90_pred_ms": 110.0, "end_gr_meas_db": 6.0, "end_gr_pred_db": 6.1},
             {"cell": "m2", "group": "matrix", "burst_ms": 10000, "level_db": -24.0, "t90_meas_ms": 900.0,
              "t90_pred_ms": 800.0, "end_gr_meas_db": 7.0, "end_gr_pred_db": 7.0}]
    return {"form": form, "device": "cuda", "seconds_total": 123.0, "variants": {name: v},
            "plain": {"single exponential": fake_variant(*plain), "combined release-shape law":
                      fake_variant(plain[0] * 1.2, plain[1] * 1.1, plain[2])},
            "recommended": name, "model": opto_model(form), "t90_vs_burst": cells,
            "t90_vs_burst_plain": {"single exponential": [dict(c, t90_pred_ms=300.0) for c in cells],
                                   "combined release-shape law": cells}}


class GateTests(unittest.TestCase):
    def test_passes(self):
        g = we.gate_memory_fit(fake_rep())
        self.assertTrue(g["passed"], g)
        self.assertAlmostEqual(g["gain"], 0.5)
        self.assertEqual(g["plain"], "single exponential")
        self.assertEqual(g["checks"], {"objective": True, "t90": True, "holdout": True})

    def test_constants(self):
        self.assertEqual(we.GATE_MIN_OBJECTIVE_GAIN, 0.15)
        self.assertEqual(we.GATE_HOLDOUT_TOLERANCE, 0.10)

    def test_objective_gain_threshold(self):
        self.assertFalse(we.gate_memory_fit(fake_rep(mem=(0.86, 0.2, 0.9)))["passed"])    # 14 % better
        self.assertTrue(we.gate_memory_fit(fake_rep(mem=(0.84, 0.2, 0.9)))["passed"])     # 16 %

    def test_t90_must_improve(self):
        g = we.gate_memory_fit(fake_rep(mem=(0.5, 0.5, 0.9)))                              # equal: no improvement
        self.assertFalse(g["passed"])
        self.assertFalse(g["checks"]["t90"])
        self.assertTrue(any("t90" in r for r in g["reasons"]))

    def test_holdout_tolerance(self):
        self.assertTrue(we.gate_memory_fit(fake_rep(mem=(0.5, 0.2, 1.09)))["passed"])
        g = we.gate_memory_fit(fake_rep(mem=(0.5, 0.2, 1.11)))
        self.assertFalse(g["passed"])
        self.assertFalse(g["checks"]["holdout"])

    def test_bound_flags_never_block(self):
        g = we.gate_memory_fit(fake_rep(flags=["tau_r3_ms at upper bound (30000)"]))
        self.assertTrue(g["passed"])
        self.assertEqual(g["flags"], ["tau_r3_ms at upper bound (30000)"])

    def test_best_plain_is_the_comparison(self):
        rep = fake_rep()
        rep["plain"]["combined release-shape law"]["objective_value"] = 0.55         # better plain fit
        g = we.gate_memory_fit(rep)
        self.assertEqual(g["plain"], "combined release-shape law")
        self.assertFalse(g["passed"])                                               # only 9 % better

    def test_no_plain_or_no_fit(self):
        rep = fake_rep()
        rep["plain"] = {}
        self.assertFalse(we.gate_memory_fit(rep)["passed"])
        self.assertFalse(we.gate_memory_fit({"variants": {}, "plain": {}})["passed"])


# ---------------------------------------------------------------------------
# superset assembly
# ---------------------------------------------------------------------------

def ref_model(release_ms: float = 100.0, mode: str = "single") -> CompressorParams:
    return CompressorParams(name="ref", attack_ms=2.0, release_ms=release_ms, release_mode=mode,
                            threshold_db=-20.0, ratio=4.0)


def rec(rep: dict, take: str, beh: str) -> dict:
    return we.fit_record(rep, take, beh, None, {"release_behaviour": beh})


class AssemblyTests(unittest.TestCase):
    def test_no_fits_fixed_reference(self):
        blocks, default, rows = we.assemble_release_behaviours(ref_model(100.0), "ref", "fixed", [])
        self.assertEqual(default, "fixed")
        self.assertEqual(list(blocks), ["fixed", "auto", "opto"])
        self.assertTrue(blocks["fixed"]["measured"])
        self.assertEqual(blocks["fixed"]["source"], "ref")
        for b in ("auto", "opto"):
            self.assertFalse(blocks[b]["measured"])
            self.assertTrue(blocks[b]["source"].startswith("inferred"))
            # the fastest release branch equals the fixed release time; the unit's attack is kept
            self.assertAlmostEqual(min(blocks[b]["opto_release_ms"]), 100.0)
            self.assertGreaterEqual(sorted(blocks[b]["opto_release_ms"])[1], 300.0)   # slow branches >= 3x fast
            self.assertEqual(blocks[b]["opto_charge_ms"][0], 2.0)
            self.assertNotIn("attack_ms", blocks[b])
        self.assertEqual(blocks["auto"]["opto_combine"], "max")
        self.assertEqual(blocks["opto"]["opto_combine"], "sum")
        self.assertEqual(len(blocks["opto"]["opto_weights"]), 3)
        self.assertGreater(blocks["opto"]["opto_dose_k"], 0.0)
        self.assertEqual(blocks["opto"]["opto_level_k"], 0.0)
        # slow branches keep the template's absolute times, charge constants are unchanged
        self.assertAlmostEqual(blocks["opto"]["opto_release_ms"][1], 1559.5992697112026)
        self.assertAlmostEqual(blocks["opto"]["opto_release_ms"][2], 7762.3001688925215)
        self.assertAlmostEqual(blocks["opto"]["opto_charge_ms"][1], 111.74968157948364)
        self.assertFalse(blocks["opto"]["fit"]["capped_to_fit_bounds"])
        self.assertEqual(blocks["opto"]["fit"]["template_fast_ms"], 13.658003974004133)
        self.assertLessEqual(max(blocks["opto"]["opto_release_ms"]), 30000.0)
        self.assertEqual([r["behaviour"] for r in rows], ["fixed", "auto", "opto"])
        self.assertEqual([r["default"] for r in rows], [True, False, False])
        self.assertEqual({r["gate"] for r in rows}, {"not run"})
        # the whole thing is a valid model, and every behaviour renders
        m = ref_model(100.0)
        import dataclasses
        m = dataclasses.replace(m, release_behaviours=blocks, release_default=default)
        validate_release_behaviours(m)
        for b in blocks:
            behaviour_params(m, b)
        UniversalCompressor(m, SR, 1).process(np.zeros((100, 1)))

    def test_opto_reference_gate_passed(self):
        r = rec(fake_rep(), "dyn_opto", "opto")
        blocks, default, rows = we.assemble_release_behaviours(ref_model(40.0), "ref", "opto", [r])
        self.assertEqual(default, "opto")
        o = blocks["opto"]
        self.assertTrue(o["measured"])
        self.assertEqual(o["source"], "dyn_opto")
        self.assertEqual(o["release_mode"], "opto")
        self.assertEqual(o["attack_ms"], 8.0)                     # the fitted attack is a block override
        self.assertEqual(o["fit"]["gate"], "passed")
        self.assertEqual(o["fit"]["variant"], "opto K=3 +dose")
        # fixed: the unit has no fixed release, inferred from the plain fit of the dynamics take
        f = blocks["fixed"]
        self.assertFalse(f["measured"])
        self.assertEqual(f["source"], "inferred: plain fit of dyn_opto")
        self.assertEqual(f["release_mode"], "single")
        self.assertEqual(f["release_ms"], 150.0)
        self.assertNotIn("attack_ms", f)                        # inferred blocks use the model's attack
        self.assertFalse(blocks["auto"]["measured"])
        self.assertEqual(rows[0]["gate"], "n/a")                 # the opto take's gate does not apply to it
        # the scaled auto template follows the inferred fixed release
        self.assertAlmostEqual(min(blocks["auto"]["opto_release_ms"]), 150.0)
        row = rows[2]
        self.assertEqual((row["behaviour"], row["gate"], row["default"], row["device"]), ("opto", "passed", True, "cuda"))
        self.assertAlmostEqual(row["objective"], 0.5)
        self.assertAlmostEqual(row["plain_objective"], 1.0)

    def test_opto_reference_gate_failed_uses_plain(self):
        r = rec(fake_rep(mem=(0.95, 0.5, 1.0)), "dyn_opto", "opto")
        self.assertFalse(r["gate"]["passed"])
        blocks, default, rows = we.assemble_release_behaviours(ref_model(40.0, "dual"), "ref", "opto", [r])
        o = blocks["opto"]
        self.assertTrue(o["measured"])                              # measured, but the plain release
        self.assertEqual(o["release_mode"], "dual")                 # the reference model's release
        self.assertEqual(o["source"], "ref")
        self.assertEqual(o["fit"]["gate"], "failed")
        self.assertIn("note", o["fit"])
        self.assertEqual(rows[2]["gate"], "failed")
        self.assertTrue(rows[2]["gate_reasons"])

    def test_auto_take_with_fixed_reference(self):
        r = rec(fake_rep("max", name="opto K=2 max"), "dyn_auto", "auto")
        blocks, default, rows = we.assemble_release_behaviours(ref_model(100.0), "ref", "fixed", [r])
        self.assertEqual(default, "fixed")
        a = blocks["auto"]
        self.assertTrue(a["measured"])
        self.assertEqual(a["opto_combine"], "max")
        self.assertEqual(a["source"], "dyn_auto")
        self.assertFalse(blocks["opto"]["measured"])
        self.assertTrue(blocks["fixed"]["measured"])

    def test_failed_gate_on_a_non_reference_behaviour_uses_that_takes_plain_fit(self):
        r = rec(fake_rep("max", mem=(0.99, 0.5, 1.0), name="opto K=2 max"), "dyn_auto", "auto")
        blocks, _, _ = we.assemble_release_behaviours(ref_model(100.0), "ref", "fixed", [r])
        a = blocks["auto"]
        self.assertTrue(a["measured"])
        self.assertEqual(a["release_mode"], "single")
        self.assertEqual(a["release_ms"], 150.0)
        self.assertEqual(a["fit"]["gate"], "failed")

    def test_program_dependent_fixed(self):
        passed = rec(fake_rep(name="opto K=2 +dose"), "dyn_r0.1", "fixed")
        blocks, _, rows = we.assemble_release_behaviours(ref_model(100.0), "ref", "fixed", [passed])
        self.assertEqual(blocks["fixed"]["release_mode"], "opto")
        self.assertEqual(blocks["fixed"]["source"], "dyn_r0.1")
        self.assertTrue(blocks["fixed"]["measured"])
        failed = rec(fake_rep(mem=(0.99, 0.5, 1.0), name="opto K=2 +dose"), "dyn_r0.1", "fixed")
        blocks, _, rows = we.assemble_release_behaviours(ref_model(100.0), "ref", "fixed", [failed])
        self.assertEqual(blocks["fixed"]["release_mode"], "single")
        self.assertEqual(blocks["fixed"]["release_ms"], 100.0)
        self.assertEqual(blocks["fixed"]["source"], "ref")
        self.assertEqual(rows[0]["gate"], "failed")

    def test_fixed_from_a_recorded_fixed_take_when_the_reference_is_auto(self):
        blocks, default, _ = we.assemble_release_behaviours(
            ref_model(500.0, "dual"), "ref", "auto", [], fixed_take=("rel_0.3", ref_model(300.0)))
        self.assertEqual(default, "auto")
        self.assertTrue(blocks["fixed"]["measured"])
        self.assertEqual(blocks["fixed"]["source"], "rel_0.3")
        self.assertEqual(blocks["fixed"]["release_ms"], 300.0)
        self.assertTrue(blocks["auto"]["measured"])                  # the reference take itself
        self.assertEqual(blocks["auto"]["source"], "ref")
        self.assertAlmostEqual(min(blocks["opto"]["opto_release_ms"]), 300.0)

    def test_failed_fit_falls_back_to_inferred(self):
        bad = {"take": "dyn_opto", "behaviour": "opto", "mode": None, "error": "RuntimeError: boom",
               "settings": {}}
        blocks, _, rows = we.assemble_release_behaviours(ref_model(100.0), "ref", "fixed", [bad])
        self.assertFalse(blocks["opto"]["measured"])
        self.assertIn("fit of dyn_opto failed: RuntimeError: boom", rows[2]["note"])
        self.assertNotIn("no dynamics take", rows[2]["note"])
        # for the reference behaviour the plain (reference) release is used and the failure is named
        blocks, _, rows = we.assemble_release_behaviours(ref_model(40.0), "ref", "opto", [bad])
        self.assertTrue(blocks["opto"]["measured"])
        self.assertEqual(blocks["opto"]["source"], "ref")
        self.assertEqual(rows[2]["note"], "fit of dyn_opto failed: RuntimeError: boom - plain release used")

    def test_fixed_take_keeps_its_own_attack_only_when_different(self):
        same = ref_model(300.0)
        same.attack_ms = ref_model().attack_ms
        blocks, _, _ = we.assemble_release_behaviours(ref_model(500.0, "dual"), "ref", "auto", [],
                                                      fixed_take=("rel", same))
        self.assertNotIn("attack_ms", blocks["fixed"])
        other = ref_model(300.0)
        other.attack_ms = 7.5
        blocks, _, _ = we.assemble_release_behaviours(ref_model(500.0, "dual"), "ref", "auto", [],
                                                      fixed_take=("rel", other))
        self.assertEqual(blocks["fixed"]["attack_ms"], 7.5)

    def test_cached_rows_and_skipped_note(self):
        r = rec(fake_rep(), "dyn_opto", "opto")
        r["all_cached"], r["fit_seconds_orig"] = True, 210.0
        blocks, default, rows = we.assemble_release_behaviours(ref_model(40.0), "ref", "opto", [r])
        self.assertTrue(rows[2]["cached"])
        self.assertEqual(rows[2]["orig_seconds"], 210.0)
        self.assertIsNone(rows[0]["device"])                    # inferred: "-"
        from complens.memory_screen import behaviours_section
        html = behaviours_section(rows, [r], {"enabled": True, "available": True}, default)
        self.assertIn("cached (orig 210 s)", html)
        _, _, rows = we.assemble_release_behaviours(ref_model(100.0), "ref", "fixed", [],
                                                    skipped={"fixed": "dynamics take dyn_r0.1 not fitted: no memory"})
        self.assertIn("not fitted", rows[0]["note"])

    def test_dyn_r_is_skipped_without_memory(self):
        rows = [{"probe": "dynamics", "ok": True, "id": "dyn_r0.1", "mode": None,
                 "settings": {"release_behaviour": "fixed"}},
                {"probe": "dynamics", "ok": True, "id": "dyn_opto", "mode": None,
                 "settings": {"release_behaviour": "opto"}}]
        none = {"screens": {"screen": {"verdict": "none", "release_behaviour": "fixed", "mode": None}}}
        self.assertEqual(list(we._dyn_skip(rows, none)), ["dyn_r0.1"])
        for v in ("memory", "inconclusive"):
            mem = {"screens": {"screen": {"verdict": v, "release_behaviour": "fixed", "mode": None}}}
            self.assertEqual(we._dyn_skip(rows, mem), {})
        self.assertEqual(we._dyn_skip(rows, {"screens": {}}), {})          # no screen: unknown, fit

    def test_scaled_template_caps_and_attack(self):
        blk, info = we.scaled_template("opto", 1.5, 13.658003974004133)     # the template itself
        self.assertFalse(info["capped_to_fit_bounds"])
        self.assertFalse(info["slow_branches_raised_to_3x_fast"])
        self.assertAlmostEqual(blk["opto_release_ms"][2], 7762.3001688925215)
        self.assertEqual(blk["opto_charge_ms"][0], 1.5)
        blk, info = we.scaled_template("auto", 1.0, 1500.0)                 # slow branch raised to 3x
        self.assertAlmostEqual(min(blk["opto_release_ms"]), 1500.0)
        self.assertAlmostEqual(max(blk["opto_release_ms"]), 4500.0)
        self.assertTrue(info["slow_branches_raised_to_3x_fast"])
        blk, info = we.scaled_template("opto", 1.0, 20000.0)                # capped at the fit bound
        self.assertEqual(max(blk["opto_release_ms"]), 30000.0)
        self.assertTrue(info["capped_to_fit_bounds"])

    def test_fixed_release_ms(self):
        self.assertEqual(we.fixed_release_ms({"release_mode": "single", "release_ms": 80.0}), 80.0)
        self.assertEqual(we.fixed_release_ms({"release_mode": "dual", "release_ms": 80.0,
                                              "release_fast_ms": 30.0}), 30.0)
        self.assertEqual(we.fixed_release_ms({"release_mode": "opto", "opto_release_ms": [40.0, 900.0]}), 40.0)

    def test_modelled_summary_and_sections(self):
        from complens.memory_screen import behaviours_section, modelled_summary
        recs = [rec(fake_rep(), "dyn_opto", "opto")]
        m = modelled_summary(recs)
        self.assertTrue(m["opto"]["passed"])
        blocks, default, rows = we.assemble_release_behaviours(ref_model(40.0), "ref", "opto", recs)
        html = behaviours_section(rows, recs, {"enabled": True, "available": True}, default)
        self.assertIn("Release behaviours", html)
        self.assertIn("inferred (not measured)", html)
        self.assertIn("t90 vs burst length", html)
        self.assertIn("10000", html)


# ---------------------------------------------------------------------------
# path re-rooting, take resolution, cache key
# ---------------------------------------------------------------------------

def write_take(project: Path, folder: str, tid: str, probe: str, **extra) -> Path:
    d = project / "takes" / folder
    d.mkdir(parents=True, exist_ok=True)
    (d / "take.json").write_text(json.dumps({"id": tid, "probe": probe, **extra}), encoding="utf-8")
    return d


class PathTests(unittest.TestCase):
    def test_reroot_missing_and_present_original(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            orig = root / "orig"
            (orig / "session_probes" / "gen_1" / "dynamics").mkdir(parents=True)
            (orig / "session_probes" / "gen_1" / "dynamics" / "probe.wav").write_bytes(b"orig")
            ref = orig / "session_probes" / "gen_1" / "dynamics" / "probe.wav"
            copy_ = root / "copy"
            import shutil
            shutil.copytree(orig, copy_)
            (copy_ / "session_probes" / "gen_1" / "dynamics" / "probe.wav").write_bytes(b"copy")
            # the original is still there: the copy's file must be read
            got = we.resolve_take_path(copy_, str(ref))
            self.assertEqual(got.read_bytes(), b"copy")
            self.assertEqual(got, copy_ / "session_probes" / "gen_1" / "dynamics" / "probe.wav")
            # the original is deleted
            shutil.rmtree(orig)
            got = we.resolve_take_path(copy_, str(ref))
            self.assertEqual(got.read_bytes(), b"copy")
            # a project that still points at its own files is unchanged
            own = copy_ / "session_probes" / "gen_1" / "dynamics" / "probe.wav"
            self.assertEqual(we.resolve_take_path(copy_, str(own)), own)
            # relative paths are relative to the project
            self.assertEqual(we.resolve_take_path(copy_, "session_probes/gen_1/dynamics/probe.wav"), own)

    def test_reroot_falls_back_to_the_original_when_the_copy_lacks_the_file(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            f = root / "orig" / "session_probes" / "gen_2" / "x.wav"
            f.parent.mkdir(parents=True)
            f.write_bytes(b"x")
            (root / "copy").mkdir()
            self.assertEqual(we.resolve_take_path(root / "copy", str(f)), f)

    def test_library_probe_as_is_or_via_current_library(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            proj = root / "proj"
            proj.mkdir()
            lib = root / "libA" / "probes" / "48000" / "main" / "probe.wav"
            lib.parent.mkdir(parents=True)
            lib.write_bytes(b"lib")
            self.assertEqual(we.resolve_take_path(proj, str(lib)), lib)          # exists: as is
            new = root / "newlib"
            (new / "48000" / "main").mkdir(parents=True)
            (new / "48000" / "main" / "probe.wav").write_bytes(b"new")
            gone = root / "libB" / "probes" / "48000" / "main" / "probe.wav"     # missing
            old = os.environ.get("COMPLENS_PROBE_LIBRARY")
            os.environ["COMPLENS_PROBE_LIBRARY"] = str(new)
            try:
                self.assertEqual(we.resolve_take_path(proj, str(gone)).read_bytes(), b"new")
            finally:
                if old is None:
                    os.environ.pop("COMPLENS_PROBE_LIBRARY")
                else:
                    os.environ["COMPLENS_PROBE_LIBRARY"] = old
            self.assertEqual(we.resolve_take_path(proj, str(gone)), gone)        # nowhere: unchanged

    def test_take_resolution_is_exact(self):
        from complens import opto_torch as ot
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            write_take(proj, "02_ref", "ref", "main_long", reference=True)
            write_take(proj, "03_dyn_opto", "dyn_opto", "dynamics")
            write_take(proj, "04_dyn_r0.6", "dyn_r0.6", "dynamics")
            write_take(proj, "05_noid", "x", "dynamics")
            (proj / "plan.json").write_text(json.dumps({"takes": [{"index": 6, "id": "planid"}]}))
            (proj / "takes" / "06_planid").mkdir()
            (proj / "takes" / "06_planid" / "take.json").write_text(json.dumps({"index": 6, "probe": "dynamics"}))
            self.assertEqual(ot.resolve_project_take(proj, "dyn_opto").name, "03_dyn_opto")
            self.assertEqual(ot.resolve_project_take(proj, "03_dyn_opto").name, "03_dyn_opto")
            self.assertEqual(ot.resolve_project_take(proj, "planid").name, "06_planid")
            self.assertEqual(ot.resolve_project_take(proj, str(proj / "takes" / "02_ref")).name, "02_ref")
            for bad in ("opto", "r0.6", "dyn_r0", "ref_", "nothing"):       # no suffix / prefix matching
                with self.assertRaises(ValueError, msg=bad):
                    ot.resolve_project_take(proj, bad)
            cwd = os.getcwd()
            os.chdir(proj / "takes")
            try:
                with self.assertRaises(ValueError):                         # cwd-relative path
                    ot.resolve_project_take(proj / "nowhere", "02_ref")
            finally:
                os.chdir(cwd)
            write_take(proj, "07_dup", "dyn_opto", "dynamics")
            with self.assertRaises(ValueError):                             # ambiguous id
                ot.resolve_project_take(proj, "dyn_opto")

    def test_reference_is_mode_aware(self):
        from complens import opto_torch as ot
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            for folder, tid, mode in (("02_ref_a", "ref_a", "A"), ("03_ref_b", "ref_b", "B")):
                d = write_take(proj, folder, tid, "main", reference=True, mode=mode)
                (d / "analysis").mkdir()
                (d / "analysis" / "model.json").write_text("{}")
            self.assertEqual(ot.reference_static_model(proj, "B")[1], "ref_b")
            self.assertEqual(ot.reference_static_model(proj, "A")[1], "ref_a")
            self.assertEqual(ot.reference_take(proj, "B")[0].name, "03_ref_b")

    def test_trace_cache_key_follows_recording_and_manifest(self):
        from complens import opto_torch as ot
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "take"
            d.mkdir()
            man = Path(td) / "m.json"
            man.write_text("{}")
            (d / "recorded.wav").write_bytes(b"1234")
            k1 = ot.trace_cache_key(d, man)
            self.assertEqual(k1, ot.trace_cache_key(d, man))
            man.write_text('{"a":1}')
            k2 = ot.trace_cache_key(d, man)
            self.assertNotEqual(k1, k2)
            (d / "recorded.wav").write_bytes(b"12345")
            self.assertNotEqual(k2, ot.trace_cache_key(d, man))
            cache = Path(td) / "cache"
            n1 = ot._cache_name(cache, "trace", "dyn", "a" * 12)
            (cache / f"trace_{n1}.npz").write_bytes(b"x")
            n2 = ot._cache_name(cache, "trace", "dyn", "b" * 12)           # a newer recording drops the old one
            self.assertFalse((cache / f"trace_{n1}.npz").exists())
            self.assertNotEqual(n1, n2)

    def test_cache_folder_is_not_a_take(self):
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            write_take(proj, "02_ref", "ref", "main")
            (proj / "cache").mkdir()
            (proj / "cache" / "take.json").write_text("{}")
            self.assertEqual([d.name for d in we._take_dirs(proj)], ["02_ref"])


class FitCacheTests(unittest.TestCase):
    def test_cached_results_are_reused_and_refit_ignores_them(self):
        from complens import opto_torch as ot
        calls = []
        with tempfile.TemporaryDirectory() as td:
            c = Path(td) / "fits"
            run = lambda: calls.append(1) or {"v": len(calls)}
            r1, w1 = ot._fit_cached(c, ["k", "opto K=3", 60.0], False, run)
            r2, w2 = ot._fit_cached(c, ["k", "opto K=3", 60.0], False, run)
            self.assertEqual((w1, w2, r1, r2, len(calls)), (False, True, {"v": 1}, {"v": 1}, 1))
            _, w3 = ot._fit_cached(c, ["k", "opto K=3", 15.0], False, run)       # another budget
            _, w4 = ot._fit_cached(c, ["other", "opto K=3", 60.0], False, run)   # another trace key
            _, w5 = ot._fit_cached(c, ["k", "opto K=3", 60.0], True, run)        # --refit
            self.assertEqual((w3, w4, w5, len(calls)), (False, False, False, 4))
            self.assertEqual(ot.JOINT_BUDGET_FACTOR, 2.5)

    def test_entries_are_json_and_round_trip(self):
        from complens import opto_torch as ot
        with tempfile.TemporaryDirectory() as td:
            c = Path(td) / "fits"
            res = {"theta": np.array([1.0, 2.0]), "objective_value": np.float64(0.5), "n": np.int64(3),
                   "nan": float("nan"), "tables": {"cells": [{"t90": np.float32(2.5)}]}, "ok": np.bool_(True)}
            fresh, _ = ot._fit_cached(c, ["a"], False, lambda: res)
            cached, was = ot._fit_cached(c, ["a"], False, lambda: self.fail("must be cached"))
            self.assertTrue(was)
            self.assertEqual(fresh, cached)                       # what consumers read is identical
            self.assertEqual(cached["theta"], [1.0, 2.0])
            self.assertIsNone(cached["nan"])
            files = list(c.iterdir())
            self.assertEqual([f.suffix for f in files], [".json"])
            self.assertEqual(json.loads(files[0].read_text())["version"], ot.FIT_CODE_VERSION)
            self.assertFalse(any(f.suffix == ".pkl" for f in c.iterdir()))

    def test_corrupt_or_foreign_entries_are_refitted(self):
        from complens import opto_torch as ot
        calls = []
        with tempfile.TemporaryDirectory() as td:
            c = Path(td) / "fits"
            run = lambda: calls.append(1) or {"v": len(calls)}
            ot._fit_cached(c, ["a"], False, run)
            f = next(c.iterdir())
            for bad in ("not json {", "[1, 2]", json.dumps({"version": 0, "key": "x", "result": {}}),
                        json.dumps({"version": ot.FIT_CODE_VERSION, "key": "other", "result": {"v": 9}}),
                        json.dumps({"version": ot.FIT_CODE_VERSION, "key": "x", "result": [1]})):
                f.write_text(bad)
                n = len(calls)
                r, was = ot._fit_cached(c, ["a"], False, run)
                self.assertFalse(was, bad)
                self.assertEqual(len(calls), n + 1)
            (c / "stale.pkl").write_bytes(b"\x80\x04")           # a pickle entry is never read
            self.assertTrue(ot._fit_cached(c, ["a"], False, run)[1])

    def test_a_changed_reference_model_refits(self):
        """fit_project_behaviour keys every fit on the static model: a re-analysed reference refits."""
        from unittest import mock
        from complens import opto_fit as of
        from complens import opto_torch as ot
        calls = []

        def fake_fit_one(tr, static, objective, oi, kind, k, dose, seed, quick, **kw):
            calls.append(static.threshold_db)
            v = of.make_variant(kind, k, dose)
            return {"name": v.name, "kind": kind, "k": k, "dose": dose, "objective_value": 0.5, "n_params": v.n_params,
                    "bic": -100.0, "flags": [], "seconds": 1.0, "train_rmse_db": 0.2, "holdout_rmse_db": 0.2,
                    "t90_error": {"mean_abs_ln": 0.1}, "tables": {"cells": []}, "theta": [0.0] * v.n_params,
                    "params": {"attack_ms": 5.0, "tau_r1_ms": 30.0, "w2": 0.3, "tau_c2_ms": 300.0,
                               "tau_r2_ms": 1000.0, "k_dose": 2.0}}

        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            info = {"cache_key": "abc", "take_id": "dyn_opto", "mode": None}
            for thr, expect in ((-20.0, 1), (-20.0, 1), (-25.0, 2)):
                static = CompressorParams(threshold_db=thr)
                with mock.patch.object(ot, "build_project_trace", return_value=(None, static, info)), \
                        mock.patch.object(ot, "fit_one", fake_fit_one), \
                        mock.patch.object(ot, "resolve_device", return_value=type("D", (), {"type": "cpu", "__str__": lambda s: "cpu"})()):
                    rep = ot.fit_project_behaviour(proj, "dyn_opto", variants=["opto K=2 +dose"], plain=False,
                                                   budget_s=1.0)
                self.assertEqual(len(calls), expect, (thr, calls))
            self.assertEqual(rep["cached"], [])                     # the last one was a fresh fit
            self.assertTrue(all(f.suffix == ".json" for f in (proj / "cache" / "fits").iterdir()))

    def test_trace_key_follows_the_dynamics_analysis(self):
        from complens import opto_torch as ot
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "take"
            d.mkdir()
            (d / "recorded.wav").write_bytes(b"1234")
            man, ana = Path(td) / "m.json", Path(td) / "a.json"
            man.write_text("{}")
            ana.write_text('{"g0": 1}')
            k1 = ot.trace_cache_key(d, man, ana)
            ana.write_text('{"g0": 2}')
            self.assertNotEqual(k1, ot.trace_cache_key(d, man, ana))


class MainValidationTests(unittest.TestCase):
    def test_main_probe_validation_and_segments_run(self):
        """opto_fit.main_probe_validation / main_probe_gr_segments read 01_main of a session folder."""
        from complens import opto_fit as of
        from complens.analysis import analyze_capture, save_analysis
        from test_wizard_engine import quick_main_probe
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wav, man = quick_main_probe(root / "lib")
            sess = root / "sess" / "01_main"
            (sess / "analysis").mkdir(parents=True)
            model = CompressorParams(**UNIT, release_mode="single")
            render_through(model, wav, sess / "recorded.wav")
            import shutil
            shutil.copy2(wav, sess / "probe.wav")
            shutil.copy2(man, sess / "probe.json")
            res = analyze_capture(sess / "probe.wav", sess / "recorded.wav", sess / "probe.json", validate=False)
            save_analysis(res, sess / "analysis" / "analysis.json")
            v = of.main_probe_validation(model, root / "sess")
            self.assertIn("gr_rmse_db", v)
            self.assertIsNotNone(v["gr_rmse_db"])
            of.main_probe_gr_segments(model, root / "sess")


class LazyTorchTests(unittest.TestCase):
    def test_importing_the_engine_does_not_load_torch(self):
        import subprocess
        code = ("import sys; sys.path.insert(0, %r); import complens.wizard_engine, complens.cli; "
                "assert 'complens.opto_torch' not in sys.modules, 'opto_torch imported'; "
                "assert 'torch' not in sys.modules, 'torch imported'" % str(ROOT))
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_missing_torch_falls_back_to_no_fit(self):
        import complens
        from unittest import mock
        had = hasattr(complens, "opto_torch")
        saved = getattr(complens, "opto_torch", None)
        if had:
            delattr(complens, "opto_torch")
        lines: list[str] = []
        try:
            with mock.patch.dict(sys.modules, {"complens.opto_torch": None}), tempfile.TemporaryDirectory() as td:
                out = we.fit_release_memory(Path(td), [{"probe": "dynamics", "ok": True, "id": "dyn_opto",
                                                        "settings": {"release_behaviour": "opto"}}],
                                            5.0, "auto", log=lines.append, progress=lambda *a: None)
        finally:
            if had:
                complens.opto_torch = saved
        self.assertFalse(out["available"])
        self.assertEqual([r["take"] for r in out["records"]], ["dyn_opto"])
        self.assertIn("needs torch", out["records"][0]["error"])
        self.assertTrue(any("memory fitting needs torch" in m for m in lines), lines)

    def test_fit_stage_never_raises(self):
        from unittest import mock
        row = {"probe": "dynamics", "ok": True, "id": "dyn_opto", "mode": None,
               "settings": {"release_behaviour": "opto"}}
        quiet = dict(log=lambda m: None, progress=lambda *a: None)
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            # OSError while importing torch (a broken DLL)
            with mock.patch.object(we, "_load_opto_torch", side_effect=OSError("dll load failed")):
                out = we.fit_release_memory(proj, [row], 5.0, "auto", **quiet)
            self.assertFalse(out["available"])
            self.assertIn("dll load failed", out["records"][0]["error"])
            # a bad device
            out = we.fit_release_memory(proj, [row], 5.0, "no-such-device", **quiet)
            self.assertFalse(out["available"])
            self.assertEqual(out["records"][0]["take"], "dyn_opto")
            # a KeyError in fit_record becomes a per-take error record
            from complens import opto_torch as ot
            with mock.patch.object(ot, "fit_project_behaviour", return_value={}), \
                    mock.patch.object(we, "fit_record", side_effect=KeyError("variants")):
                out = we.fit_release_memory(proj, [row], 5.0, "cpu", **quiet)
            self.assertTrue(out["available"])
            self.assertIn("KeyError", out["records"][0]["error"])
            blocks, _, rows = we.assemble_release_behaviours(ref_model(40.0), "ref", "opto", out["records"])
            self.assertIn("fit of dyn_opto failed: KeyError", rows[2]["note"])
            # skipped takes are not fitted at all
            out = we.fit_release_memory(proj, [row], 5.0, "cpu", skip={"dyn_opto": "no memory"}, **quiet)
            self.assertEqual(out["records"], [])
            self.assertEqual(out["skipped"][0]["reason"], "no memory")

    def test_fit_budget_default_and_env(self):
        old = os.environ.pop(we.FIT_BUDGET_ENV, None)
        try:
            self.assertEqual(we.default_fit_budget(), 60.0)
            self.assertEqual(we.default_fit_budget(15), 15.0)
            os.environ[we.FIT_BUDGET_ENV] = "25"
            self.assertEqual(we.default_fit_budget(), 25.0)
            self.assertEqual(we.default_fit_budget(7), 7.0)
            os.environ[we.FIT_BUDGET_ENV] = "bogus"
            self.assertEqual(we.default_fit_budget(), 60.0)
        finally:
            os.environ.pop(we.FIT_BUDGET_ENV, None)
            if old is not None:
                os.environ[we.FIT_BUDGET_ENV] = old


# ---------------------------------------------------------------------------
# finalize on a synthetic project
# ---------------------------------------------------------------------------

def run_cli(*argv: str) -> tuple[int, str, dict]:
    buf, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
        rc = cli_main(list(argv) + ["--json"])
    out = buf.getvalue()
    lines = [ln for ln in out.splitlines() if ln.startswith("RESULT ")]
    assert lines, f"no RESULT line in:\n{out}\n{err.getvalue()}"
    return rc, out + err.getvalue(), json.loads(lines[-1][len("RESULT "):])


def render_through(model: CompressorParams, probe_wav: Path, dst: Path, latency: int = 120) -> None:
    x, sr = read_wav(probe_wav)
    y = UniversalCompressor(model, sr, 1).process(x[:, :1].astype(np.float64))[0]
    write_wav(dst, np.concatenate([np.zeros((latency, 1)), y, np.zeros((500, 1))]), sr, bit_depth=32)


def short_dynamics_config():
    from complens.dynamics_probe import DynamicsConfig
    return DynamicsConfig(
        sample_rate=SR, depths=(6.0, 12.0), durations=(0.05, 0.2, 1.0), mid_depth=6.0, deep_depth=12.0,
        gaps_s=(0.5,), hard_burst_s=1.0, trains=((3, 0.2, 0.3),), step_deep_s=0.5, step_mid_s=0.8,
        bed_s=3.0, carrier_cells_hz=(100.0, 5000.0), carrier_burst_s=0.3, random_s=3.0,
        initial_rest_s=4.0, rest_s=2.0, ref_tail_s=1.0, tail_s=3.0, end_tail_s=1.0, channels=1)


UNIT = dict(threshold_db=-30.0, ratio=4.0, attack_ms=3.0, release_ms=120.0, knee_db=4.0)


class FinalizeV3Tests(unittest.TestCase):
    """finalize on synthetic projects: no dynamics take (templates, fast) and a dyn_opto take (fit)."""

    @classmethod
    def setUpClass(cls):
        from test_wizard_engine import quick_main_probe
        cls.td = tempfile.TemporaryDirectory()
        cls.root = Path(cls.td.name)
        cls.main_wav, cls.main_json = quick_main_probe(cls.root / "lib" / "main")

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def make_project(self, name: str, behaviour: str = "fixed") -> Path:
        proj = self.root / name
        proj.mkdir()
        d = write_take(proj, "01_ref", "ref", "main", probe_wav=str(self.main_wav),
                       probe_manifest=str(self.main_json), reference=True, library_version=1,
                       settings={"release_behaviour": behaviour, "release_s": 0.12, "attack_ms": 3,
                                 "ratio": 4, "compressor": "in"})
        render_through(CompressorParams(**UNIT, release_mode="single"), self.main_wav, d / "recorded.wav")
        return proj

    def check_v3(self, proj: Path) -> dict:
        d = proj / "deliverables"
        node = json.loads((d / "hise" / "universal_compressor.node.json").read_text())
        self.assertEqual(node["version"], 5)        # the analogue stereo variant (offsets) makes it v5
        xml = (d / "hise" / "universal_compressor.xml").read_text()
        self.assertIn('<Parameter ID="Release"', xml)
        summ = json.loads((d / "summary.json").read_text())
        rb = summ["release_behaviours"]
        self.assertEqual([r["behaviour"] for r in rb["behaviours"]], ["fixed", "auto", "opto"])
        m = json.loads((d / "model.json").read_text())
        self.assertEqual(set(m["release_behaviours"]), {"fixed", "auto", "opto"})
        self.assertEqual(m["release_default"], rb["default"])
        html = (d / "report.html").read_text(encoding="utf-8")
        self.assertIn("<h2>Release behaviours</h2>", html)
        self.assertLess(html.index("Release behaviours"), html.index("<h2>Model</h2>"))
        return summ

    def test_no_memory_project_has_all_three_behaviours(self):
        proj = self.make_project("p_nomem")
        (proj / "deliverables" / "fits" / "old_take").mkdir(parents=True)
        (proj / "deliverables" / "fits" / "old_take" / "x.md").write_text("stale")
        (proj / "deliverables" / "keep.txt").write_text("keep")
        rc, text, res = run_cli("finalize", "--project", str(proj), "--no-validate", "--fit-budget", "3")
        self.assertEqual(rc, 0, text)
        self.assertIn("PROGRESS export 1.000 done", text)
        summ = self.check_v3(proj)
        rows = {r["behaviour"]: r for r in summ["release_behaviours"]["behaviours"]}
        self.assertTrue(rows["fixed"]["measured"])
        self.assertEqual(rows["fixed"]["source"], "ref")
        self.assertFalse(rows["auto"]["measured"])
        self.assertFalse(rows["opto"]["measured"])
        self.assertEqual(res["release_default"], "fixed")
        self.assertFalse((proj / "deliverables" / "fits").exists())          # stale fits cleared, none written
        self.assertTrue((proj / "deliverables" / "keep.txt").exists())       # only fits/ is cleared

    def test_no_fit_flag_matches_old_behaviour(self):
        proj = self.make_project("p_nofit")
        rc, text, res = run_cli("finalize", "--project", str(proj), "--no-validate", "--no-fit")
        self.assertEqual(rc, 0, text)
        self.check_v3(proj)

    def test_progress_lines_are_well_formed(self):
        proj = self.make_project("p_prog")
        rc, text, res = run_cli("finalize", "--project", str(proj), "--no-validate")
        prog = [ln for ln in text.splitlines() if ln.startswith("PROGRESS ")]
        self.assertTrue(prog)
        last = -1.0
        for ln in prog:
            _, stage, frac, rest = ln.split(" ", 3)
            self.assertTrue(rest)
            self.assertTrue(0.0 <= float(frac) <= 1.0)
            self.assertGreaterEqual(float(frac), last - 1e-9, ln)
            last = float(frac)

    @unittest.skipIf(os.environ.get("COMPLENS_SKIP_FIT"), "COMPLENS_SKIP_FIT set")
    def test_dyn_opto_take_is_fitted_and_gated(self):
        from complens.dynamics_probe import write_dynamics_probe
        proj = self.make_project("p_fit", behaviour="opto")
        ref_model = proj / "takes" / "01_ref"
        rc, text, _ = run_cli("analyze-take", "--project", str(proj), "--take", str(ref_model),
                              "--no-validate")
        self.assertEqual(rc, 0, text)
        truth = CompressorParams(**UNIT, release_mode="opto", opto_weights=[0.75, 0.2, 0.05],
                                 opto_charge_ms=[3.0, 150.0, 3000.0], opto_release_ms=[40.0, 900.0, 5000.0],
                                 opto_dose_k=4.0)
        cfg = short_dynamics_config()
        sp = proj / "session_probes" / "gen_1" / "dynamics"
        wav, man, _ = write_dynamics_probe(sp, cfg, CompressorParams(**UNIT), markers=True)
        d = write_take(proj, "02_dyn_opto", "dyn_opto", "dynamics", probe_wav=str(wav),
                       probe_manifest=str(man), reference=False, library_version=1,
                       settings={"release_behaviour": "opto", "compressor": "in"})
        render_through(truth, wav, d / "recorded.wav")
        t0 = time.time()
        rc, text, res = run_cli("finalize", "--project", str(proj), "--no-validate", "--fit-budget", "8")
        self.assertEqual(rc, 0, text)
        wall = time.time() - t0
        print(f"\nfinalize with a dyn_opto fit: {wall:.0f} s, device {res['fit_device']}")
        summ = self.check_v3(proj)
        rb = summ["release_behaviours"]
        self.assertEqual(rb["default"], "opto")
        self.assertEqual(len(rb["fits"]), 1)
        fit = rb["fits"][0]
        self.assertIsNone(fit.get("error"), fit)
        self.assertEqual(fit["take"], "dyn_opto")
        self.assertIn("passed", fit["gate"])
        self.assertTrue(fit["t90_vs_burst"])
        fd = proj / "deliverables" / "fits" / "dyn_opto"
        for f in ("opto_fit_project.md", "opto_fit_project.json", "model_dyn_opto_opto.json"):
            self.assertTrue((fd / f).exists(), f)
        self.assertTrue(any((proj / "cache").glob("trace_dyn_opto_*.npz")))
        self.assertTrue(any((proj / "cache").glob("maintrace_ref_*.npz")))
        self.assertEqual(fit["device"], res["fit_device"])
        rows = {r["behaviour"]: r for r in rb["behaviours"]}
        self.assertEqual(rows["opto"]["gate"], "passed" if fit["gate"]["passed"] else "failed")
        self.assertTrue(rows["opto"]["measured"])
        self.assertFalse(rows["fixed"]["measured"])
        # the cache makes a second run cheaper than the first and changes nothing structural
        self.assertIn("PROGRESS fit", text)


if __name__ == "__main__":
    unittest.main()
