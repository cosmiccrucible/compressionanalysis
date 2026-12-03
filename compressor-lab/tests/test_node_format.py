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

from complens import node_format as nf
from complens.cli import main as cli_main
from complens.export import _clean_curve
from complens.model import CompressorParams

CORE_HEADER = REPO / "hise" / "ThirdParty" / "src" / "CompLensCore.h"


def validation_models():
    out = {}
    for p in sorted((REPO / "validation_runs").glob("*/analysis/model.json")):
        out[p.parent.parent.name] = CompressorParams.from_dict(
            json.loads(p.read_text(encoding="utf-8")))
    return out


def sample_params() -> CompressorParams:
    return CompressorParams(
        name="t", topology="feedback", detector="rms", rms_window_ms=12.5,
        detector_release_ms=3.0, attack_ms=4.0, release_ms=150.0, release_mode="dual",
        release_taus_ms=[[0.0, 500.0], [10.0, 100.0]], release_fast_ms=20.0,
        release_slow_ms=700.0, release_fast_fraction=0.25, release_memory_ms=2000.0,
        release_auto_depth=0.5, release_auto_curve=1.5, hold_ms=10.0,
        threshold_db=-18.0, ratio=3.0, knee_db=6.0, knee_shape="smooth",
        curve=[[-6.0, 0.0], [0.0, 1.0], [10.0, 6.0], [30.0, 20.0]],
        ratio_ref=0.0, knee_ref=0.0, makeup_db=2.5, auto_makeup=0.25,
        input_gain_db=1.5, output_gain_db=-0.5, mix=0.75, sidechain_source="external",
        sidechain_filters=[{"kind": "highpass", "freq_hz": 120.0, "q": 0.5, "gain_db": 0.0},
                           {"kind": "highshelf", "freq_hz": 5000.0, "q": 0.7, "gain_db": 4.0}],
        stereo_link="independent", output_stage="table", output_drive=2.0, clip_level=0.5,
        output_table=[-1.0, -0.5, 0.0, 0.5, 1.0], output_table_range=0.9)


class NodeFormatTests(unittest.TestCase):
    def test_layout_constants(self):
        self.assertEqual(nf.LENGTH, len(nf.encode(CompressorParams())))
        self.assertEqual(nf.CURVE_OFFSET, 3 + len(nf.SCALARS))
        self.assertEqual(nf.LENGTH_V1, nf.TABLE_OFFSET + 2 + 129)
        self.assertEqual(nf.LENGTH_V1, 335)
        self.assertEqual(nf.LENGTH, 337)
        self.assertEqual(nf.EXT_OFFSET, nf.LENGTH_V1)

    def test_header_and_float32(self):
        d = nf.encode(sample_params())
        self.assertEqual(d[0], 7031.0)
        self.assertEqual(d[1], 2.0)
        self.assertEqual(d[2], 337.0)
        self.assertEqual(d[2], float(len(d)))
        self.assertTrue(all(float(np.float32(v)) == v for v in d))
        self.assertTrue(all(np.isfinite(d)))

    def test_round_trip(self):
        p = sample_params()
        r = nf.decode(nf.encode(p))
        s = r["scalars"]
        f32 = lambda v: float(np.float32(v))
        for name in ("rms_window_ms", "detector_release_ms", "attack_ms", "release_ms",
                     "release_fast_ms", "release_slow_ms", "release_fast_fraction",
                     "release_memory_ms", "release_auto_depth", "release_auto_curve", "hold_ms",
                     "threshold_db", "ratio", "knee_db", "makeup_db", "auto_makeup",
                     "input_gain_db", "output_gain_db", "mix", "output_drive", "clip_level"):
            self.assertEqual(s[name], f32(getattr(p, name)), name)
        # ratio_ref / knee_ref fall back like generate_cpp_header
        self.assertEqual(s["ratio_ref"], f32(p.ratio))
        self.assertEqual(s["knee_ref"], f32(p.knee_db))
        self.assertEqual(r["names"], {
            "topology": "feedback", "detector": "rms", "release_mode": "dual",
            "knee_shape": "smooth", "sidechain_source": "external",
            "stereo_link": "independent", "output_stage": "table"})
        self.assertEqual(len(r["release_taus"]), 2)
        self.assertEqual(r["release_taus"][1], (10.0, 100.0))
        self.assertEqual([f["kind"] for f in r["filters"]], ["highpass", "highshelf"])
        self.assertEqual(r["filters"][1]["gain_db"], 4.0)
        self.assertEqual(r["output_table"], [-1.0, -0.5, 0.0, 0.5, 1.0])
        self.assertAlmostEqual(r["output_table_range"], 0.9, places=6)

    def test_refs_when_set(self):
        p = dataclasses.replace(sample_params(), ratio_ref=5.0, knee_ref=3.0)
        s = nf.decode(nf.encode(p))["scalars"]
        self.assertEqual(s["ratio_ref"], 5.0)
        self.assertEqual(s["knee_ref"], 3.0)

    def test_enum_mapping(self):
        cases = {
            "topology": nf.TOPOLOGY, "detector": nf.DETECTOR, "stereo_link": nf.STEREO_LINK,
            "release_mode": nf.RELEASE_MODE, "output_stage": nf.OUTPUT_STAGE,
            "sidechain_source": nf.SIDECHAIN_SOURCE, "knee_shape": nf.KNEE_SHAPE,
        }
        self.assertEqual(nf.TOPOLOGY, ("feedforward", "feedback"))
        self.assertEqual(nf.DETECTOR, ("peak", "rms"))
        self.assertEqual(nf.STEREO_LINK, ("max", "mean", "sum", "independent"))
        self.assertEqual(nf.RELEASE_MODE, ("single", "program", "dual", "auto", "opto"))
        self.assertEqual(nf.OUTPUT_STAGE, ("none", "tanh", "clip", "table"))
        self.assertEqual(nf.SIDECHAIN_SOURCE, ("input", "output", "external"))
        self.assertEqual(nf.FILTER_KIND, ("highpass", "lowpass", "peaking", "lowshelf", "highshelf"))
        for field, values in cases.items():
            for i, v in enumerate(values):
                extra = {}
                if field == "release_mode" and v == "opto":
                    extra = dict(opto_weights=[1.0], opto_charge_ms=[5.0], opto_release_ms=[100.0])
                p = dataclasses.replace(CompressorParams(), **{field: v}, **extra)
                d = nf.encode(p)
                self.assertEqual(d[nf.HEADER + nf.SCALARS.index(field)], float(i), (field, v))
        with self.assertRaises(ValueError):
            nf.encode(dataclasses.replace(CompressorParams(), stereo_link="bogus"))
        with self.assertRaises(ValueError):
            nf.encode(dataclasses.replace(CompressorParams(), sidechain_filters=[
                {"kind": "tilt", "freq_hz": 1000.0, "q": 0.7, "gain_db": 1.0}]))

    def test_decode_rejects_bad_arrays(self):
        d = nf.encode(CompressorParams())
        for bad in (
            [8000.0] + d[1:],                       # magic
            d[:1] + [4.0] + d[2:],                  # unknown version
            d[:1] + [0.0] + d[2:],                  # unknown version
            d[:2] + [float(nf.LENGTH + 1)] + d[3:],  # declared length
            d[:2] + [float(nf.LENGTH_V1)] + d[3:],   # v2 with a v1 length
            d[:1] + [1.0] + d[2:],                  # v1 with a v2 length
            d[:-1],                                 # short
            [],
        ):
            with self.assertRaises(ValueError):
                nf.decode(bad)
        self.assertEqual(nf.decode(d + [0.0])["length"], nf.LENGTH)  # longer is fine

    def _with_ext(self, count, lin):
        d = nf.encode(CompressorParams())
        d[nf.EXT_OFFSET] = count
        d[nf.EXT_OFFSET + 1] = lin
        return d

    def test_release_lin_round_trip(self):
        p = dataclasses.replace(sample_params(), release_ms=1.0e6, release_lin_db_s=4.3)
        d = nf.encode(p)
        self.assertEqual(len(d), 337)
        self.assertEqual(d[nf.EXT_OFFSET], 1.0)
        r = nf.decode(d)
        self.assertEqual(r["version"], 2)
        self.assertEqual(r["release_lin_db_s"], float(np.float32(4.3)))
        self.assertEqual(r["scalars"]["release_ms"], 1.0e6)
        self.assertEqual(nf.decode(nf.encode(sample_params()))["release_lin_db_s"], 0.0)

    def test_version1_compat_decode(self):
        d = nf.encode(sample_params())
        v1 = [d[0], 1.0, float(nf.LENGTH_V1)] + d[3:nf.LENGTH_V1]
        self.assertEqual(len(v1), 335)
        r = nf.decode(v1)
        self.assertEqual(r["version"], 1)
        self.assertEqual(r["length"], 335)
        self.assertEqual(r["release_lin_db_s"], 0.0)
        self.assertEqual(r["scalars"], nf.decode(d)["scalars"])
        self.assertEqual(r["output_table"], nf.decode(d)["output_table"])
        self.assertEqual(nf.decode(v1 + [9.0, 9.0])["length"], 335)  # trailing ignored
        with self.assertRaises(ValueError):
            nf.decode(v1[:-1])

    def test_extension_rejections(self):
        for count, lin in ((0.0, 1.0), (-1.0, 1.0), (1.0, -0.5), (1.0, float("nan")),
                           (1.0, float("inf")), (1.5, 1.0)):
            with self.assertRaises(ValueError, msg=(count, lin)):
                nf.decode(self._with_ext(count, lin))
        nf.decode(self._with_ext(1.0, 0.0))  # zero is valid

    def test_encode_clamps_negative_rate(self):
        p = dataclasses.replace(CompressorParams(), release_lin_db_s=-3.0)
        self.assertEqual(nf.decode(nf.encode(p))["release_lin_db_s"], 0.0)

    def test_node_release_default_not_clamped(self):
        p = dataclasses.replace(CompressorParams(), release_ms=72000.0, release_lin_db_s=4.3)
        self.assertEqual(nf.node_parameters(p)["Release"], 72000.0)

    def test_extension_layout_matches_core_header(self):
        text = CORE_HEADER.read_text(encoding="utf-8")
        self.assertIn("constexpr int kVersion1 = 1;", text)
        for const, value in (("kLengthV1", nf.LENGTH_V1), ("kLength", nf.LENGTH),
                             ("kExtOffset", nf.EXT_OFFSET), ("kExtCount", nf.EXT_COUNT)):
            m = re.search(rf"constexpr int {const} = ([^;]+);", text)
            self.assertIsNotNone(m, const)
        self.assertIn("kLengthV1 = kTableOffset + 2 + kTableValues;", text)
        self.assertIn("kExtOffset = kLengthV1;", text)
        self.assertIn("kLength = kExtOffset + 1 + kExtCount;", text)
        self.assertEqual(nf.EXT_COUNT, 1)

    def test_empty_model_has_empty_blocks(self):
        r = nf.decode(nf.encode(CompressorParams()))
        self.assertEqual(r["curve"], [])
        self.assertEqual(r["release_taus"], [])
        self.assertEqual(r["filters"], [])
        self.assertEqual(r["output_table"], [])

    def test_long_tables_are_resampled(self):
        p = dataclasses.replace(
            CompressorParams(), release_mode="program",
            release_taus_ms=[[float(i), 1000.0 - 10.0 * i] for i in range(20)],
            output_stage="table", output_table=[float(i) for i in range(200)])
        r = nf.decode(nf.encode(p))
        self.assertEqual(len(r["release_taus"]), 16)
        self.assertEqual(r["release_taus"][0], (0.0, 1000.0))
        self.assertEqual(r["release_taus"][-1], (19.0, 810.0))
        self.assertEqual(len(r["output_table"]), 129)
        self.assertEqual(r["output_table"][-1], 199.0)

    def test_curve_keeps_subthreshold_part(self):
        p = sample_params()
        full = nf.decode(nf.encode(p))["curve"]
        self.assertEqual(full[0], (-6.0, 0.0))
        self.assertEqual(len(full), 4)  # <= 64 points are kept exactly
        legacy = nf.decode(nf.encode(p, legacy_curve=True))["curve"]
        expect = _clean_curve(p.curve, 64)
        self.assertEqual(len(legacy), len(expect))
        self.assertEqual(legacy[0], (0.0, 1.0))  # points with over_db < 0 are gone

    def test_curve_resample_and_monotonic(self):
        xs = np.linspace(-10.0, 50.0, 200)
        ys = np.maximum(xs, 0.0) * 0.5
        ys[100] = 0.0  # non monotonic dip
        p = dataclasses.replace(CompressorParams(), curve=[[float(a), float(b)] for a, b in zip(xs, ys)])
        c = nf.decode(nf.encode(p))["curve"]
        self.assertEqual(len(c), 64)
        self.assertEqual(c[0][0], -10.0)
        self.assertAlmostEqual(c[-1][0], 50.0, places=4)
        self.assertTrue(all(b2 >= b1 for (_, b1), (_, b2) in zip(c, c[1:])))

    def test_validation_models_encode(self):
        models = validation_models()
        self.assertEqual(len(models), 6)
        for name, p in models.items():
            d = nf.encode(p)
            self.assertEqual(len(d), nf.LENGTH, name)
            r = nf.decode(d)
            self.assertEqual(len(r["curve"]), len(p.curve), name)
            self.assertEqual(r["names"]["stereo_link"], p.stereo_link, name)
            self.assertEqual(r["names"]["detector"], p.detector, name)
            self.assertEqual(len(r["filters"]), len(p.sidechain_filters), name)
            self.assertAlmostEqual(r["scalars"]["threshold_db"], p.threshold_db, places=4)

    def test_scalar_names_match_core_header(self):
        text = CORE_HEADER.read_text(encoding="utf-8")
        m = re.search(r"enum Scalar\s*\{(.*?)\};", text, re.S)
        self.assertIsNotNone(m)
        body = re.sub(r"//[^\n]*", "", m.group(1))
        names = [n.strip() for n in body.split(",") if n.strip()]
        names = [re.sub(r"\s*=.*", "", n) for n in names]
        self.assertEqual(names[-1], "kScalarCount")
        norm = lambda n: n.lower().replace("_", "")
        self.assertEqual([norm(n[1:]) for n in names[:-1]], [norm(n) for n in nf.SCALARS])
        for const, value in (("kCurvePoints", nf.CURVE_POINTS), ("kTauPoints", nf.TAU_POINTS),
                             ("kFilterSlots", nf.FILTER_SLOTS), ("kTableValues", nf.TABLE_VALUES),
                             ("kHeader", nf.HEADER), ("kVersion", nf.VERSION)):
            mm = re.search(rf"constexpr int {const} = (\d+);", text)
            self.assertIsNotNone(mm, const)
            self.assertEqual(int(mm.group(1)), value, const)
        self.assertIn("constexpr float kMagic = 7031.0f;", text)

    def test_core_header_is_ascii(self):
        CORE_HEADER.read_bytes().decode("ascii")

    def test_write_node_json(self):
        p = sample_params()
        with tempfile.TemporaryDirectory() as d:
            path = nf.write_node_json(p, Path(d) / "x.node.json", profile="clone")
            doc = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(doc["format"], "complens-node")
        self.assertEqual(doc["version"], 2)
        self.assertEqual(doc["profile"], "clone")
        self.assertEqual(doc["name"], "t")
        self.assertEqual(len(doc["data"]), nf.LENGTH)
        self.assertEqual([float(np.float32(v)) for v in doc["data"]], nf.encode(p))
        self.assertEqual(list(doc["parameters"]), list(nf.NODE_PARAMETERS))
        prm = doc["parameters"]
        self.assertEqual(prm["Threshold"], -18.0)
        self.assertEqual(prm["Input"], 1.5)
        self.assertEqual(prm["Stereo Link"], 3.0)
        self.assertEqual(prm["SC Source"], 2.0)
        self.assertEqual(prm["SC HPF"], 120.0)
        self.assertEqual(prm["SC LPF"], 20000.0)
        with self.assertRaises(ValueError):
            nf.write_node_json(p, Path(tempfile.gettempdir()) / "never.json", profile="nope")

    def test_cli_export_node(self):
        model = next(iter(sorted((REPO / "validation_runs").glob("*/analysis/model.json"))))
        with tempfile.TemporaryDirectory() as d:
            rc = cli_main(["export", str(model), "--out", d, "--name", "nodetest", "--node"])
            self.assertEqual(rc, 0)
            doc = json.loads((Path(d) / "nodetest.node.json").read_text(encoding="utf-8"))
            self.assertEqual(len(doc["data"]), nf.LENGTH)
            # without --node no file is written
            with tempfile.TemporaryDirectory() as d2:
                cli_main(["export", str(model), "--out", d2, "--name", "plain"])
                self.assertFalse((Path(d2) / "plain.node.json").exists())


if __name__ == "__main__":
    unittest.main()
