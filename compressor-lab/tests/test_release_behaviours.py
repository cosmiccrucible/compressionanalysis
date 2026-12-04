"""Switchable release (Revision 7, Phase 2): model, switch state mapping, node format v3, exports,
and the C++ core against the Python renderer.

The C++ parity tests need MSVC (cl.exe); they are skipped when it is not installed. They use short
probe excerpts (the full 40 s table is tools/cpp_parity/release_parity.py).
"""

import copy
import dataclasses
import hashlib
import json
import math
import re
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "cpp_parity"))

from complens import node_format as nf
from complens.export import (_ext_info, generate_cpp_header, generate_network_xml,
                             generate_snex_header, release_profile, write_hise_export)
from complens.model import (RELEASE_BLOCK_FIELDS, CompressorParams, UniversalCompressor,
                            behaviour_order, behaviour_params, default_behaviour, map_release_state,
                            release_form)

CORE_HEADER = REPO / "hise" / "ThirdParty" / "src" / "CompLensCore.h"
SR = 48000

# ---------------------------------------------------------------------------
# models and signals
# ---------------------------------------------------------------------------

OPTO_FULL = {"release_mode": "opto", "opto_weights": [0.6, 0.3, 0.1], "opto_charge_ms": [5.0, 80.0, 900.0],
             "opto_release_ms": [40.0, 400.0, 2500.0], "opto_dose_k": 8.0, "opto_level_k": 2.0,
             "opto_hist_k": 4.0, "opto_hist_mid": True}
OPTO_FULL_B = dict(OPTO_FULL, opto_release_ms=[70.0, 300.0, 3500.0], opto_dose_k=3.0)   # same structure
BLOCKS = {
    "single": {"release_mode": "single", "release_ms": 200.0},
    "lin": {"release_mode": "single", "release_ms": 5000.0, "release_lin_db_s": 9.0},
    "program": {"release_mode": "program", "release_ms": 300.0,
                "release_taus_ms": [[0.0, 800.0], [6.0, 300.0], [18.0, 60.0]]},
    "dual": {"release_mode": "dual", "release_fast_ms": 30.0, "release_slow_ms": 700.0,
             "release_fast_fraction": 0.35, "hold_ms": 10.0},
    "auto": {"release_mode": "auto", "release_fast_ms": 50.0, "release_slow_ms": 900.0,
             "release_memory_ms": 2000.0, "release_auto_depth": 0.8, "release_auto_curve": 1.3},
    "opto_sum": OPTO_FULL,
    "opto_sum_b": OPTO_FULL_B,
    "opto_sum_plain": {"release_mode": "opto", "opto_weights": [0.7, 0.3], "opto_charge_ms": [5.0, 300.0],
                       "opto_release_ms": [50.0, 1500.0]},
    "opto_max": {"release_mode": "opto", "opto_weights": [1.0, 0.9], "opto_charge_ms": [2.0, 600.0],
                 "opto_release_ms": [60.0, 3400.0], "opto_combine": "max"},
}


def base(**kw) -> dict:
    d = dict(name="t", threshold_db=-30.0, ratio=4.0, knee_db=6.0, attack_ms=5.0, release_ms=200.0,
             makeup_db=0.0, curve=[], knee_shape="quadratic", detector="peak", detector_release_ms=5.0)
    d.update(kw)
    return d


def meta(block: dict, measured=True, source="take") -> dict:
    return dict(block, measured=measured, source=source)


def model(blocks: dict, default: str = "") -> CompressorParams:
    return CompressorParams.from_dict(dict(base(), release_behaviours=blocks, release_default=default))


def three_model() -> CompressorParams:
    return model({"fixed": meta(BLOCKS["single"], True, "ref"),
                  "auto": meta(dict(BLOCKS["opto_max"], attack_ms=1.5), True, "dyn_auto"),
                  "opto": meta(BLOCKS["opto_sum"], False, "inferred")}, default="fixed")


def burst_signal(seconds: float = 3.0, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    env = np.where((t % 1.0) < 0.5, 0.35, 0.01)
    return (env * np.sin(2 * np.pi * 440 * t) + 0.02 * rng.standard_normal(n))[:, None]


def tone(seconds: float, db: float = -10.0) -> np.ndarray:
    n = int(seconds * SR)
    return (10 ** (db / 20.0) * np.sin(2 * np.pi * 1000 * np.arange(n) / SR))[:, None]


def state_gr(u: UniversalCompressor, c: int = 0) -> float:
    """The GR the active behaviour's state represents (what the next sample starts from)."""
    form = release_form(u.p)
    if form == "single":
        return float(u.gr[c])
    if form == "dual":
        return float(u.gr_fast[c] + u.gr_slow[c])
    if form == "auto":
        mem = min(max(u.release_memory[c], 0.0), 24.0) / 12.0
        w = min(max(u.release_auto_depth * mem ** u.release_auto_curve, 0.0), 1.0)
        return float((1.0 - w) * u.gr_fast[c] + w * u.gr_slow[c])
    y = u.opto_y[c]
    return float(max(y) if form == "opto_max" else sum(y))


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------

class ModelTests(unittest.TestCase):
    def test_default_is_empty_and_round_trips(self):
        p = CompressorParams()
        self.assertEqual(p.release_behaviours, {})
        self.assertEqual(p.release_default, "")
        self.assertIs(behaviour_params(p), p)
        self.assertEqual(default_behaviour(p), "")
        self.assertEqual(CompressorParams.from_dict(p.to_dict()), p)
        m = three_model()
        again = CompressorParams.from_dict(json.loads(json.dumps(m.to_dict())))
        self.assertEqual(again, m)
        self.assertEqual(again.release_behaviours["opto"]["measured"], False)

    def test_display_order_measured_first(self):
        m = model({"opto": meta(BLOCKS["opto_sum"], False), "fixed": meta(BLOCKS["single"], True),
                   "auto": meta(BLOCKS["auto"], True)})
        self.assertEqual(behaviour_order(m), ["fixed", "auto", "opto"])
        self.assertEqual(default_behaviour(m), "fixed")
        self.assertEqual(default_behaviour(dataclasses.replace(m, release_default="opto")), "opto")

    def test_behaviour_params_resolution(self):
        m = three_model()
        r = behaviour_params(m, "auto")
        self.assertEqual(r.release_behaviours, {})
        self.assertEqual(r.release_mode, "opto")
        self.assertEqual(r.opto_combine, "max")
        self.assertEqual(r.attack_ms, 1.5)                       # the override
        self.assertEqual(behaviour_params(m, "fixed").attack_ms, m.attack_ms)   # no override
        self.assertEqual(r.threshold_db, m.threshold_db)
        # absent release fields are the defaults, not the top-level release fields
        top = dataclasses.replace(m, release_fast_ms=999.0, hold_ms=5.0)
        self.assertEqual(behaviour_params(top, "fixed").release_fast_ms, 0.0)
        self.assertEqual(behaviour_params(top, "fixed").hold_ms, 0.0)

    def test_validation_errors(self):
        good = meta(BLOCKS["single"])
        bad = [
            ({"slow": good}, ""),                                           # unknown name
            ({"fixed": []}, ""),                                            # not a dict
            ({"fixed": dict(good, bogus=1.0)}, ""),                         # unknown field
            ({"fixed": dict(good, measured="yes")}, ""),                    # measured type
            ({"fixed": dict(good, source=3)}, ""),
            ({"fixed": dict(good, fit=[1])}, ""),
            ({"fixed": dict(good, release_mode="warp")}, ""),               # mode
            ({"fixed": dict(good, release_ms=float("nan"))}, ""),           # non-finite
            ({"fixed": dict(good, release_ms=-5.0)}, ""),
            ({"fixed": dict(good, release_lin_db_s=-1.0)}, ""),
            ({"opto": {"release_mode": "opto", "opto_weights": [1.0, 0.5], "opto_charge_ms": [1.0],
                       "opto_release_ms": [10.0, 100.0]}}, ""),             # list lengths
            ({"opto": dict(BLOCKS["opto_sum"], opto_combine="min")}, ""),
            ({"opto": {"release_mode": "opto", "opto_weights": [1.0], "opto_charge_ms": [1.0],
                       "opto_release_ms": [10.0], "opto_dose_k": 1.0}}, ""),  # dose needs 2 branches
            ({"fixed": dict(good, release_taus_ms=[[1.0]])}, ""),
            ({"fixed": dict(good, opto_weights=[[1.0]])}, ""),
            ({"fixed": good}, "opto"),                                       # default not a block
        ]
        for blocks, default in bad:
            with self.assertRaises(ValueError, msg=(blocks, default)):
                model(blocks, default)
        with self.assertRaises(ValueError):                                 # default without blocks
            CompressorParams.from_dict(dict(base(), release_default="fixed"))
        model({"fixed": good})                                              # a valid one

    def test_single_block_renders_like_the_plain_model(self):
        """A model with one block is bit-identical to the plain model of that behaviour."""
        x = burst_signal(2.0)
        for name, block in BLOCKS.items():
            plain = CompressorParams.from_dict(dict(base(), **block))
            wrapped = model({"fixed": dict(block)})
            a, ga = UniversalCompressor(plain, SR, 1).process(x, record_gr=True)
            b, gb = UniversalCompressor(wrapped, SR, 1).process(x, record_gr=True)
            self.assertTrue(np.array_equal(a, b) and np.array_equal(ga, gb), name)

    def test_empty_behaviours_use_the_top_level_fields(self):
        x = burst_signal(1.5)
        for block in (BLOCKS["dual"], BLOCKS["opto_max"], BLOCKS["lin"]):
            p = CompressorParams.from_dict(dict(base(), **block))
            u = UniversalCompressor(p, SR, 1)
            self.assertIs(u.p, p)
            self.assertEqual(u.release_behaviours(), [])
            self.assertEqual(u.behaviour, "")
            with self.assertRaises(ValueError):
                u.set_release_behaviour("fixed")


# ---------------------------------------------------------------------------
# switching
# ---------------------------------------------------------------------------

FORMS = ["single", "lin", "program", "dual", "auto", "opto_sum", "opto_sum_b", "opto_sum_plain", "opto_max"]


class SwitchTests(unittest.TestCase):
    def test_default_and_run_time_selection(self):
        m = three_model()
        x = burst_signal(1.0)
        for name in ("fixed", "auto", "opto"):
            ref = UniversalCompressor(behaviour_params(m, name), SR, 1).process(x, record_gr=True)[1]
            u = UniversalCompressor(dataclasses.replace(m, release_default=name), SR, 1)
            self.assertEqual(u.behaviour, name)
            self.assertTrue(np.array_equal(u.process(x, record_gr=True)[1], ref), name)
            # run-time selection from the start state: the same as selecting at load
            v = UniversalCompressor(m, SR, 1)
            v.set_release_behaviour(name)
            self.assertTrue(np.array_equal(v.process(x, record_gr=True)[1], ref), name)
        u = UniversalCompressor(m, SR, 1)
        self.assertEqual(u.release_behaviours(), ["fixed", "auto", "opto"])
        u.set_release_behaviour(2)
        self.assertEqual(u.behaviour, "opto")
        for bad in ("nope", 1.5, None, True):
            with self.assertRaises(ValueError):
                u.set_release_behaviour(bad)
        # integers clamp to 0 .. count-1 exactly like CompLensCore and the generated headers
        u.set_release_behaviour(3)
        self.assertEqual(u.behaviour, "opto")
        u.set_release_behaviour(-4)
        self.assertEqual(u.behaviour, "fixed")
        u.set_release_behaviour(np.int64(99))
        self.assertEqual(u.behaviour, "opto")
        # a model without behaviours ignores an index (as the core does) but rejects a name
        v = UniversalCompressor(CompressorParams(), SR, 1)
        v.set_release_behaviour(2)
        with self.assertRaises(ValueError):
            v.set_release_behaviour("fixed")

    def test_no_state_step_between_every_pair_of_forms(self):
        x = burst_signal(1.2)
        for a in FORMS:
            for b in FORMS:
                if a == b:
                    continue
                m = model({"fixed": BLOCKS[a], "auto": BLOCKS[b]}, "fixed")
                u = UniversalCompressor(m, SR, 1)
                u.process(x)
                g = float(u.gr[0])
                self.assertGreater(g, 1.0)
                u.set_release_behaviour("auto")
                self.assertAlmostEqual(float(u.gr[0]), g, places=12, msg=(a, b))
                self.assertAlmostEqual(state_gr(u), g, places=9, msg=(a, b))

    def test_rendered_step_at_the_switch_is_small(self):
        """On a steady tone the first sample of the new behaviour moves by at most 0.01 dB."""
        x = tone(2.2)
        n0 = int(2.0 * SR)
        for a, b in (("single", "opto_max"), ("dual", "opto_sum"), ("auto", "dual"), ("opto_max", "program"),
                     ("opto_sum", "opto_sum_plain"), ("lin", "auto")):
            m = model({"fixed": BLOCKS[a], "auto": BLOCKS[b]}, "fixed")
            u = UniversalCompressor(m, SR, 1)
            _, g1 = u.process(x[:n0], record_gr=True)
            u.set_release_behaviour("auto")
            _, g2 = u.process(x[n0:], record_gr=True)
            self.assertLessEqual(abs(g2[0, 0] - g1[-1, 0]), 0.01, (a, b))

    def test_state_mapping_per_form(self):
        old = behaviour_params(model({"fixed": BLOCKS["single"]}), "fixed")
        g = 7.5
        gf, gs, mem, hold, y = map_release_state(old, behaviour_params(model({"fixed": BLOCKS["dual"]}), "fixed"), g, [0.0])
        self.assertAlmostEqual(gf, g * 0.35)
        self.assertAlmostEqual(gs, g * 0.65)
        self.assertEqual((mem, hold), (0.0, 0.0))
        gf, gs, mem, hold, y = map_release_state(old, behaviour_params(model({"fixed": BLOCKS["auto"]}), "fixed"), g, [0.0])
        self.assertEqual((gf, gs, mem, hold), (g, g, g, 0.0))
        w = [0.6, 0.3, 0.1]
        o_sum = behaviour_params(model({"fixed": BLOCKS["opto_sum"]}), "fixed")
        y = map_release_state(old, o_sum, g, [0.0])[4]
        self.assertAlmostEqual(sum(y), g)
        for yi, wi in zip(y, w):
            self.assertAlmostEqual(yi, g * wi)
        o_max = behaviour_params(model({"fixed": BLOCKS["opto_max"]}), "fixed")
        y = map_release_state(old, o_max, g, [0.0])[4]
        self.assertAlmostEqual(max(y), g)
        self.assertAlmostEqual(y[1] / y[0], 0.9)
        # carried between opto blocks with the same variant structure (shape kept, combiner = g)
        o_b = behaviour_params(model({"fixed": BLOCKS["opto_sum_b"]}), "fixed")
        carried = map_release_state(o_sum, o_b, 6.0, [4.0, 1.5, 0.5])[4]
        self.assertAlmostEqual(sum(carried), 6.0)
        self.assertAlmostEqual(carried[0] / carried[1], 4.0 / 1.5)
        self.assertAlmostEqual(carried[2] / carried[1], 0.5 / 1.5)
        # a different structure (no dose / level / hist) resets to the weight split
        o_plain = behaviour_params(model({"fixed": BLOCKS["opto_sum_plain"]}), "fixed")
        fresh = map_release_state(o_sum, o_plain, 6.0, [4.0, 1.5])[4]
        self.assertAlmostEqual(fresh[0], 6.0 * 0.7)
        self.assertAlmostEqual(fresh[1], 6.0 * 0.3)
        # sum -> max with the same structure: carried and rescaled so the max is g
        o_max_full = behaviour_params(model({"fixed": dict(OPTO_FULL, opto_combine="max")}), "fixed")
        y = map_release_state(o_sum, o_max_full, 6.0, [4.0, 1.5, 0.5])[4]
        self.assertAlmostEqual(max(y), 6.0)
        self.assertAlmostEqual(y[1] / y[0], 1.5 / 4.0)

    def test_opto_history_is_carried_in_a_render(self):
        """Switching between opto blocks with the same structure keeps the history; a fresh
        distribution does not."""
        m = model({"fixed": BLOCKS["opto_sum"], "auto": BLOCKS["opto_sum_b"]}, "fixed")
        u = UniversalCompressor(m, SR, 1)
        u.process(tone(3.0))
        before = list(u.opto_y[0])
        g = sum(before)
        u.set_release_behaviour("auto")
        after = u.opto_y[0]
        self.assertAlmostEqual(sum(after), g, places=9)
        for a, b in zip(after, before):
            self.assertAlmostEqual(a / sum(after), b / g, places=9)

    def test_two_channels_and_sidechain_path(self):
        m = three_model()
        x = np.concatenate([burst_signal(1.0), 0.7 * burst_signal(1.0, seed=4)], axis=1)
        u = UniversalCompressor(m, SR, 2)
        u.process(x)
        g = u.gr.copy()
        u.set_release_behaviour("opto")
        np.testing.assert_allclose(u.gr, g)
        # external sidechain takes the generic loop: the switch works there too
        u.process(x, sidechain=x)
        u.set_release_behaviour("fixed")
        self.assertEqual(u.behaviour, "fixed")

    def test_set_params_keeps_the_active_behaviour(self):
        m = three_model()
        u = UniversalCompressor(m, SR, 1)
        u.set_release_behaviour("auto")
        u.set_params(dataclasses.replace(m, threshold_db=-25.0))
        self.assertEqual(u.behaviour, "auto")
        self.assertEqual(u.p.release_mode, "opto")
        self.assertEqual(u.p.threshold_db, -25.0)


# ---------------------------------------------------------------------------
# node format version 3
# ---------------------------------------------------------------------------

class NodeFormatV3Tests(unittest.TestCase):
    def test_layout_constants(self):
        self.assertEqual(nf.VERSION, 5)   # Revision 9; v3 stays readable (NodeFormatV3 below)
        self.assertEqual(nf.LENGTH_V2, 337)
        self.assertEqual(nf.BLOCK_SIZE, len(nf.BLOCK_FIELDS))
        self.assertEqual(nf.LENGTH_V3, nf.LENGTH_V2 + 2 + 3 * nf.BLOCK_SIZE)
        self.assertEqual(len(nf.encode(three_model())), nf.LENGTH_V3)

    def test_plain_models_stay_version_2(self):
        d = nf.encode(CompressorParams())
        self.assertEqual((d[1], len(d)), (2.0, 337))
        self.assertEqual(nf.decode(d)["behaviours"], [])
        d3 = nf.encode(CompressorParams(), version=3)
        self.assertEqual(d3[1], 3.0)
        self.assertEqual(d3[3:337], d[3:337])
        self.assertEqual(nf.decode(d3)["behaviours"], [])

    def test_round_trip(self):
        m = three_model()
        d = nf.encode(m)
        self.assertEqual((d[0], d[1], d[2]), (7031.0, 3.0, float(nf.LENGTH_V3)))
        self.assertTrue(all(float(np.float32(v)) == v for v in d))
        r = nf.decode(d)
        self.assertEqual(r["version"], 3)
        self.assertEqual(r["default_behaviour"], 0)
        self.assertEqual([(b["name"], b["measured"]) for b in r["behaviours"]],
                         [("fixed", True), ("auto", True), ("opto", False)])
        fixed, auto, opto = r["behaviours"]
        self.assertEqual(fixed["release_mode"], "single")
        self.assertEqual(fixed["attack_ms"], 5.0)                       # no override: the resolved (top) attack, never 0
        self.assertEqual(auto["attack_ms"], 1.5)
        self.assertEqual(auto["opto"]["combine"], "max")
        self.assertEqual(auto["opto"]["weights"], [1.0, float(np.float32(0.9))])
        self.assertEqual(opto["opto"]["combine"], "sum")
        self.assertTrue(opto["opto"]["hist_mid"])
        self.assertEqual(opto["opto"]["weights"], [float(np.float32(v)) for v in OPTO_FULL["opto_weights"]])
        self.assertEqual(opto["opto"]["dose_k"], 8.0)
        # the scalar block describes the default behaviour
        self.assertEqual(r["scalars"]["release_ms"], 200.0)
        m2 = dataclasses.replace(m, release_default="opto")
        r2 = nf.decode(nf.encode(m2))
        self.assertEqual(r2["default_behaviour"], 2)
        self.assertEqual(r2["names"]["release_mode"], "opto")

    def test_display_order_and_program_taus(self):
        m = model({"opto": meta(BLOCKS["opto_sum"], False), "fixed": meta(BLOCKS["program"], True)}, "opto")
        r = nf.decode(nf.encode(m))
        self.assertEqual([b["name"] for b in r["behaviours"]], ["fixed", "opto"])
        self.assertEqual(r["default_behaviour"], 1)
        self.assertEqual(r["behaviours"][0]["release_taus"][2], (18.0, 60.0))
        self.assertEqual(nf.node_parameters(m)["Release Type"], 1.0)

    def test_opto_without_behaviours_is_one_block(self):
        p = CompressorParams.from_dict(dict(base(), **BLOCKS["opto_max"]))
        d = nf.encode(p)
        self.assertEqual(d[1], 3.0)
        r = nf.decode(d)
        self.assertEqual([b["name"] for b in r["behaviours"]], ["opto"])
        self.assertEqual(r["names"]["release_mode"], "opto")
        self.assertEqual(r["behaviours"][0]["opto"]["combine"], "max")
        self.assertNotIn("Release Type", nf.node_parameters(CompressorParams()))

    def test_v2_files_still_load(self):
        p = CompressorParams.from_dict(dict(base(), **BLOCKS["dual"]))
        d = nf.encode(p)
        self.assertEqual(d[1], 2.0)
        r = nf.decode(d)
        self.assertEqual(r["version"], 2)
        self.assertEqual(r["names"]["release_mode"], "dual")
        v1 = [d[0], 1.0, float(nf.LENGTH_V1)] + d[3:nf.LENGTH_V1]
        self.assertEqual(nf.decode(v1)["version"], 1)

    def test_encode_limits(self):
        k5 = dict(BLOCKS["opto_sum_plain"], opto_weights=[0.2] * 5, opto_charge_ms=[1.0] * 5,
                  opto_release_ms=[10.0] * 5)
        with self.assertRaises(ValueError):
            nf.encode(model({"opto": k5}))
        with self.assertRaises(ValueError):
            nf.encode(model({"opto": BLOCKS["opto_sum"]}), version=2)

    def test_decode_rejects_bad_v3(self):
        d = nf.encode(three_model())
        o = nf.BEHAVIOUR_OFFSET
        b = lambda i, name: o + 2 + i * nf.BLOCK_SIZE + nf.BLOCK_FIELDS.index(name)
        cases = [
            (o, 4.0), (o, 1.5), (o + 1, 3.0), (o + 1, -1.0),                 # count / default
            (b(0, "name"), 3.0), (b(1, "name"), 0.0),                         # name id / duplicate
            (b(0, "measured"), 2.0), (b(2, "opto_hist_mid"), 0.5), (b(1, "opto_combine"), 2.0),
            (b(0, "release_mode"), 5.0), (b(1, "opto_k"), 0.0), (b(1, "opto_k"), 5.0),
            (b(0, "tau_count"), 17.0), (b(0, "release_lin_db_s"), -1.0), (b(2, "opto_dose_k"), -1.0),
            (b(0, "release_ms"), float("nan")),
        ]
        for idx, value in cases:
            bad = list(d)
            bad[idx] = value
            with self.assertRaises(ValueError, msg=(idx, value)):
                nf.decode(bad)
        bad = list(d)
        bad[nf.HEADER + nf.SCALARS.index("release_mode")] = 5.0
        with self.assertRaises(ValueError):
            nf.decode(bad)
        with self.assertRaises(ValueError):
            nf.decode(d[:-1])
        self.assertEqual(nf.decode(d + [0.0])["length"], nf.LENGTH_V3)

    def test_opto_top_mode_needs_a_block(self):
        d = nf.encode(CompressorParams.from_dict(dict(base(), **BLOCKS["opto_max"])))
        bad = list(d)
        bad[nf.BEHAVIOUR_OFFSET] = 0.0
        with self.assertRaises(ValueError):
            nf.decode(bad)

    def test_write_node_json(self):
        m = three_model()
        with tempfile.TemporaryDirectory() as d:
            doc = json.loads(nf.write_node_json(m, Path(d) / "x.node.json").read_text(encoding="utf-8"))
        self.assertEqual(doc["version"], 3)
        self.assertEqual(len(doc["data"]), nf.LENGTH_V3)
        self.assertEqual(doc["parameters"]["Release Type"], 0.0)
        self.assertEqual(doc["parameters"]["Release"], 200.0)
        rel = doc["release"]
        self.assertEqual(rel["parameter"], "Release Type")
        self.assertEqual([b["label"] for b in rel["behaviours"]], ["Fixed", "Auto", "Opto (inferred)"])
        self.assertEqual([b["source"] for b in rel["behaviours"]], ["ref", "dyn_auto", "inferred"])

    def test_block_layout_matches_core_header(self):
        text = CORE_HEADER.read_text(encoding="utf-8")
        m = re.search(r"enum BlockField\s*\{(.*?)\};", text, re.S)
        self.assertIsNotNone(m)
        body = re.sub(r"//[^\n]*", "", m.group(1))
        names = [re.sub(r"\s*=.*", "", n).strip() for n in body.split(",") if n.strip()]
        self.assertEqual(names[-1], "kBlockSize")
        # enumerators with a value: scalar fields, then the array starts (taus / opto weights ...)
        norm = lambda n: n.lower().replace("_", "")
        first = [norm(n[2:]) for n in names[:names.index("kBTaus")]]
        expect = [norm(f) for f in nf.BLOCK_FIELDS[:nf.BLOCK_FIELDS.index("tau_count") + 1]]
        self.assertEqual([x.replace("ms", "ms") for x in first], expect)
        for const, value in (("kMaxBehaviours", nf.MAX_BEHAVIOURS), ("kMaxOptoBranches", nf.MAX_OPTO_BRANCHES),
                             ("kVersion2", 2), ("kVersion3", 3), ("kVersion4", 4), ("kVersion", 5)):
            mm = re.search(rf"constexpr int {const} = (\d+);", text)
            self.assertIsNotNone(mm, const)
            self.assertEqual(int(mm.group(1)), value, const)
        self.assertIn("kBehaviourOffset = kLength;", text)
        self.assertIn("kLengthV3 = kBehaviourOffset + 2 + kMaxBehaviours * kBlockSize;", text)
        # the opto field offsets agree with BLOCK_FIELDS
        self.assertIn("kBOptoK = kBTaus + 2 * kTauPoints,", text)
        self.assertEqual(nf.BLOCK_FIELDS.index("opto_k"), nf.BLOCK_FIELDS.index("tau_0_gr") + 2 * nf.TAU_POINTS)
        self.assertEqual(nf.BLOCK_FIELDS.index("opto_charge_0") - nf.BLOCK_FIELDS.index("opto_weight_0"),
                         nf.MAX_OPTO_BRANCHES)
        self.assertEqual(nf.BLOCK_FIELDS.index("opto_dose_k") - nf.BLOCK_FIELDS.index("opto_release_0"),
                         nf.MAX_OPTO_BRANCHES)
        self.assertEqual(nf.BLOCK_FIELDS[-1], "opto_lin_db_s")


# ---------------------------------------------------------------------------
# exports
# ---------------------------------------------------------------------------

OLD_HASHES = {   # sha256 of the generate_cpp_header / snex / xml output of plain models as of Revision 9
    # (pre-Revision-7 text plus the Revision 8 additions: GR Distortion parameter, four-way link,
    # hysteresis / GR distortion code, and the Revision 9 Analogue Stereo parameter with its flag
    # setter). The audio of these plain models is bit-identical to the pre-Revision-8 headers
    # (checked by compiling both and comparing output and GR).
    "single": ("9850a681bffa02f6774a566fc76a70412d455dae3ece20ade3728bca23956013",
              "35dbf01a661e96d98fcd9066fc9790ac31e924fee610c4a5312d794dc50cbb6a",
              "074f4b51a43b9b6b82ff3578fb41049b6a91979560c54b917f57aadfdbfebbe4"),
    "dual": ("750fcbcdb15b3cbe6dc3448a0fca65ded62b372d210aa4f5bf05390a8b037275",
            "3c59b3bedc86fa42c77153ce73cc860cbc1e9600a94d7a65255e0b2ae652df75",
            "74019738022de0439e3e41df2a9f374e10c7e4e73c3e3ca294dd4329a9249451"),
    "auto": ("8226df6b2c1665bde56d0640359c4f573fa5f4221b5940444e325956ce063741",
            "d15d7d6233498eb0f27986349ac540f16af04bbb987ab458f36e29d7374abfa2",
            "74019738022de0439e3e41df2a9f374e10c7e4e73c3e3ca294dd4329a9249451"),
}
OLD_MODELS = {
    "single": CompressorParams(threshold_db=-24.0, ratio=3.0, knee_db=4.0, attack_ms=6.0, release_ms=150.0,
                               makeup_db=2.0, curve=[[0.0, 0.0], [6.0, 3.0], [20.0, 12.0]]),
    "dual": CompressorParams(release_mode="dual", release_fast_ms=25.0, release_slow_ms=500.0,
                             release_fast_fraction=0.4, hold_ms=0.0),
    "auto": CompressorParams(release_mode="auto", release_fast_ms=70.0, release_slow_ms=900.0,
                             release_memory_ms=1200.0, release_auto_depth=0.8, release_auto_curve=1.2),
}


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class ExportTests(unittest.TestCase):
    def test_plain_models_generate_the_same_text_as_before(self):
        for name, p in OLD_MODELS.items():
            self.assertIsNone(_ext_info(p), name)
            got = (sha(generate_cpp_header(p)), sha(generate_snex_header(p)), sha(generate_network_xml(p)))
            self.assertEqual(got, OLD_HASHES[name], name)

    def test_opto_and_behaviours_are_supported(self):
        for p in (three_model(), CompressorParams.from_dict(dict(base(), **BLOCKS["opto_max"])),
                  CompressorParams.from_dict(dict(base(), **BLOCKS["opto_sum"]))):
            cpp = generate_cpp_header(p)
            snex = generate_snex_header(p)
            xml = generate_network_xml(p)
            self.assertEqual(cpp.count("{") - cpp.count("}"), 0)
            self.assertEqual(snex.count("{") - snex.count("}"), 0)
            self.assertIn("optoStep", cpp)
            self.assertIn("optoStep0", snex)
            self.assertEqual(ET.fromstring(xml).tag, "Network")
            for text in (cpp, snex):
                tokens = re.findall(r"(?<![\w.])[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?f", text)
                self.assertEqual([t for t in tokens if "." not in t and "e" not in t.lower()], [])
                text.encode("ascii")
        bad = CompressorParams()
        object.__setattr__(bad, "release_mode", "warp")
        for fn in (generate_cpp_header, generate_snex_header, generate_network_xml):
            with self.assertRaises(ValueError):
                fn(bad)

    def test_release_parameter_is_a_discrete_selector(self):
        m = three_model()
        specs = release_profile("clone", m)
        rel = [s for s in specs if s.id == "Release"]
        self.assertEqual(len(rel), 1)
        s = rel[0]
        self.assertEqual((s.minimum, s.maximum, s.step, s.default, s.field), (0.0, 2.0, 1.0, 0.0, "release_behaviour"))
        self.assertEqual(s.choices, ("Fixed", "Auto", "Opto (inferred)"))
        self.assertEqual([x.id for x in specs][:5], ["Threshold", "Ratio", "Knee", "Attack", "Release"])
        # a profile without a Release control gets it appended
        la = release_profile("la2a", m)
        self.assertEqual([x.id for x in la][-3:], ["Release", "GR Distortion", "Analogue Stereo"])   # Release keeps its HEAD index
        # one behaviour: the profile is unchanged (Release stays the time in ms)
        one = release_profile("clone", model({"fixed": BLOCKS["single"]}))
        self.assertEqual([x for x in one if x.id == "Release"][0].field, "release_ms")
        # the XML parameter and the code agree
        xml = ET.fromstring(generate_network_xml(m))
        el = [e for e in xml.findall(".//Parameter") if e.attrib["ID"] == "Release"][0]
        self.assertEqual((el.attrib["MinValue"], el.attrib["MaxValue"], el.attrib["StepSize"],
                          el.attrib["DefaultValue"]), ("0", "2", "1", "0"))
        index = [x.id for x in specs].index("Release")
        cpp = generate_cpp_header(m)
        self.assertIn(f"case {index}: setReleaseBehaviour((int)(value + 0.5f)); break;", cpp)
        self.assertIn('"Fixed", "Auto", "Opto (inferred)"', cpp)
        snex = generate_snex_header(m)
        self.assertIn(f"P == {index}) {{ setReleaseBehaviour((int)(v + 0.5)); }}", snex)

    def test_lin_program_and_hold_models_use_the_extended_code(self):
        for block in (BLOCKS["lin"], BLOCKS["program"], BLOCKS["dual"]):
            p = CompressorParams.from_dict(dict(base(), **block))
            self.assertIsNotNone(_ext_info(p))
        self.assertIsNone(_ext_info(CompressorParams.from_dict(dict(base(), release_mode="dual",
                                                                    release_fast_ms=20.0, release_slow_ms=300.0))))

    def test_write_hise_export_files(self):
        m = three_model()
        with tempfile.TemporaryDirectory() as d:
            paths = write_hise_export(m, d, node_name="three")
            self.assertEqual(sorted(paths), ["cpp", "readme", "snex", "xml"])
            readme = paths["readme"].read_text(encoding="utf-8")
            self.assertIn("Release behaviours", readme)
            self.assertIn("0 Fixed (measured)", readme)
            self.assertIn("2 Opto (inferred)", readme)
            self.assertIn("Release Type", readme)
            for p in paths.values():
                p.read_bytes().decode("ascii")


# ---------------------------------------------------------------------------
# C++ core against Python (needs MSVC)
# ---------------------------------------------------------------------------

try:
    import release_parity as rp
    HAVE_CPP = rp.cpp_available() and (rp.HW / "la2a_15min_s2" / "model_la2a_opto.json").exists()
except Exception:   # pragma: no cover - missing soundfile / files
    rp = None
    HAVE_CPP = False


@unittest.skipUnless(HAVE_CPP, "MSVC or the hardware models are not available")
class CppParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rp.build_driver(force=True)
        cls.x = rp.probe_excerpt(8.0)

    def check(self, row):
        self.assertLessEqual(row["rms"], rp.RMS_TOL, row)
        if "step_cpp" in row:
            self.assertLessEqual(row["win"], rp.STEP_TOL, row)

    def test_single_dual_auto_program(self):
        syn = rp.synthetic_models()
        P = CompressorParams.from_dict
        hw = rp.hardware_models()
        for name, p in (("single", P(hw["la2a_single"])), ("dual", syn["dual"]),
                        ("legacy auto", syn["legacy_auto"]), ("program", syn["program"])):
            self.check(rp.compare(name, p, self.x))

    def test_opto_sum_and_max(self):
        hw = rp.hardware_models()
        P = CompressorParams.from_dict
        for name in ("la2a_opto", "ssl_max", "ssl_k3_histmid"):
            self.check(rp.compare(name, P(hw[name]), self.x))

    def test_three_behaviour_switching(self):
        hw = rp.hardware_models()
        syn = rp.synthetic_models()
        for name, m in (("fixed/auto/opto", rp.three_behaviour_model(hw)),
                        ("dual/auto/opto", rp.forms_model_1(hw, syn)),
                        ("program+lin/max/opto", rp.forms_model_2(hw, syn))):
            frames = rp.steady_switch_frames(m, self.x, len(self.x), period_s=1.0, window_s=0.3)
            sw = rp.switch_schedule(frames, len(m.release_behaviours))
            self.assertGreaterEqual(len(sw), 5)
            self.check(rp.compare(name, m, self.x, sw))

    def test_block_size_does_not_matter(self):
        hw = rp.hardware_models()
        m = rp.three_behaviour_model(hw)
        frames = rp.steady_switch_frames(m, self.x, len(self.x), period_s=1.0, window_s=0.3)
        sw = rp.switch_schedule(frames, 3)
        _, g1 = rp.render_cpp(m, self.x, sw, block=512)
        _, g2 = rp.render_cpp(m, self.x, sw, block=37)
        np.testing.assert_array_equal(g1, g2)

    def test_generated_headers(self):
        hw = rp.hardware_models()
        m = rp.parametric(rp.three_behaviour_model(hw))
        frames = rp.steady_switch_frames(m, self.x, len(self.x), period_s=1.0, window_s=0.3)
        sw = rp.switch_schedule(frames, 3)
        _, gp = rp.render_python(m, self.x, sw)
        for kind in ("cpp", "snex"):
            gc, _ = rp.render_header(m, self.x, sw, "t_" + kind, kind)
            rms = float(np.sqrt(np.mean((gc - gp) ** 2)))
            self.assertLessEqual(rms, rp.RMS_TOL, kind)
            self.assertLessEqual(rp.window_diff(gp, gc, sw), rp.STEP_TOL, kind)


class AttackOverrideTests(unittest.TestCase):
    """A block without its own attack inherits the model's top-level attack; the node format
    carries the resolved attack of every block (the scalar attack is the default behaviour's)."""

    def omitting_model(self):
        opto = dict(BLOCKS["opto_sum"], attack_ms=87.8)
        return model({"opto": meta(opto, True, "ref"), "fixed": meta(dict(BLOCKS["single"]), False, "inferred"),
                      "auto": meta(dict(BLOCKS["dual"]), False, "inferred")}, "opto")

    def test_every_block_encodes_its_resolved_attack(self):
        m = self.omitting_model()
        self.assertEqual(m.attack_ms, 5.0)
        r = nf.decode(nf.encode(m))
        att = {b["name"]: b["attack_ms"] for b in r["behaviours"]}
        self.assertEqual(att, {"opto": float(np.float32(87.8)), "fixed": 5.0, "auto": 5.0})
        self.assertTrue(all(b["attack_ms"] > 0.0 for b in r["behaviours"]))
        # the scalar attack of the file is the default behaviour's
        self.assertEqual(r["scalars"]["attack_ms"], float(np.float32(87.8)))

    @unittest.skipUnless(HAVE_CPP, "MSVC or the hardware models are not available")
    def test_cpp_renders_inherited_attack_like_python(self):
        rp.build_driver(force=True)
        x = rp.probe_excerpt(8.0)
        m = rp.attack_override_model(rp.hardware_models())
        for default in ("opto", "fixed", "auto"):
            q = dataclasses.replace(m, release_default=default)
            for sw in ([], [(int(k * 1.0 * SR), k % 3) for k in range(1, 7)]):
                _, gp = rp.render_python(q, x, sw)
                _, gc = rp.render_cpp(q, x, sw, tag="atk_" + default)
                self.assertLessEqual(float(np.max(np.abs(gc - gp))), 1e-3, (default, bool(sw)))

    def test_headers_keep_the_attack_knob_across_switches(self):
        m = self.omitting_model()
        cpp = generate_cpp_header(m)
        self.assertIn("attackScale_ = b.attackMs / std::max(attackRefMs_, 1.0e-6f);", cpp)
        self.assertIn("parameters_.attackMs = attackKnobMs_ * attackScale_;", cpp)
        self.assertIn("attackKnobMs_ = std::max(0.01f, v);", cpp)
        snex = generate_snex_header(m)
        self.assertIn("attackKnob = (float)v; attackMs = attackKnob * attackScale;", snex)
        self.assertIn("attackMs = attackKnob * attackScale;", snex)
        # plain models are unaffected
        self.assertNotIn("attackKnob", generate_cpp_header(CompressorParams()))
        self.assertNotIn("attackKnob", generate_snex_header(CompressorParams()))


class CoreHeaderTests(unittest.TestCase):
    def test_core_header_is_ascii(self):
        CORE_HEADER.read_bytes().decode("ascii")
        for p in (REPO / "hise").rglob("*"):
            if p.is_file():
                p.read_bytes().decode("ascii")


if __name__ == "__main__":
    unittest.main()
