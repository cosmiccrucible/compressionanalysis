"""Revision 8 wizard integration: the hysteresis / detector / stereo link probes in the plan, the session
probes, analyze-take on the new kinds (an invalid take is Failed with its reason), and finalize on a
synthetic project whose takes are rendered through UniversalCompressor with a known hysteresis, GR
distortion, RMS detector and stereo link (each stage recovered, the report sections written, the fit
cache used, a failing stage never stopping the export). Old projects (no new takes) finalize as before.

unittest, numpy only. Outputs go to scratch\\rev8\\integ when COMPLENS_REV8_OUT is not set to something
else; the projects are built in a temporary folder.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from complens import wizard_engine as we  # noqa: E402
from complens.audio import read_wav, write_wav  # noqa: E402
from complens.cli import main as cli_main  # noqa: E402
from complens.model import CompressorParams, UniversalCompressor  # noqa: E402
from test_wizard_engine import la2a_questionnaire, quick_main_probe, ssl_questionnaire  # noqa: E402

SR_NEW = 16000            # the new probes are made and rendered at 16 kHz to keep the tests short
LATENCY = 120
UNIT = dict(threshold_db=-30.0, ratio=4.0, attack_ms=1.0, release_ms=100.0, knee_db=0.0)
H_TRUE = 2.0
K2_TRUE = [0.004, 0.0003]
K3_TRUE = [0.03, -0.0005]
BASE = {"release_behaviour": "fixed", "release_s": 0.1, "attack_ms": 1, "ratio": 4, "compressor": "in"}


def run_cli(*argv: str) -> tuple[int, str, dict]:
    buf, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
        rc = cli_main(list(argv) + ["--json"])
    out = buf.getvalue()
    lines = [ln for ln in out.splitlines() if ln.startswith("RESULT ")]
    assert lines, f"no RESULT line in:\n{out}\n{err.getvalue()}"
    return rc, out + err.getvalue(), json.loads(lines[-1][len("RESULT "):])


def make_plan(q: dict, **kw) -> dict:
    lib = {"library_version": 3, "sample_rate": 48000, "probes": {
        "main": {"duration_s": 184.0}, "main_long": {"duration_s": 609.0}}}
    return we.build_plan(we.normalize_questionnaire(q), lib, 48000, **kw)


def ids(plan: dict) -> list[str]:
    return [t["id"] for t in plan["takes"]]


# ---------------------------------------------------------------------------
# plan and questionnaire
# ---------------------------------------------------------------------------

class PlanRev8Tests(unittest.TestCase):
    def test_hyst_and_det_are_optional_ticked_phase_2(self):
        for q in (ssl_questionnaire(), la2a_questionnaire()):
            plan = make_plan(q)
            t = {x["id"]: x for x in plan["takes"]}
            for tid, probe in (("hyst", "hysteresis"), ("det", "detector")):
                self.assertEqual((t[tid]["probe"], t[tid]["phase"]), (probe, 2))
                self.assertTrue(t[tid]["optional"] and t[tid]["default_selected"], tid)
                self.assertFalse(t[tid]["reference"])
                self.assertEqual(t[tid]["settings"], t["ref"]["settings"])      # the main / reference settings
                self.assertGreater(t[tid]["est_duration_s"], 30.0)
            self.assertNotIn("stereo", t)
            order = ids(plan)
            self.assertLess(order.index("ref"), order.index("hyst"))
            self.assertLess(order.index("ref"), order.index("det"))

    def test_stereo_take_needs_channels_2_and_stereo_io(self):
        for channels, io_, want in ((1, True, False), (2, False, False), (2, True, True), ("stereo", True, True),
                                    ("mono", True, False), (None, True, False)):
            q = ssl_questionnaire(channels=channels) if channels is not None else \
                {k: v for k, v in ssl_questionnaire().items() if k != "channels"}
            plan = make_plan(q, stereo_io=io_)
            self.assertEqual("stereo" in ids(plan), want, (channels, io_))
        plan = make_plan(ssl_questionnaire(channels=2), stereo_io=True)
        st = next(x for x in plan["takes"] if x["id"] == "stereo")
        self.assertEqual((st["probe"], st["phase"]), ("stereo_link", 2))
        self.assertTrue(st["optional"] and st["default_selected"])
        self.assertEqual(st["settings"], next(x for x in plan["takes"] if x["id"] == "ref")["settings"])
        self.assertIn("Patch both channels", st["instructions"])
        self.assertGreater(st["est_duration_s"], 100.0)
        self.assertEqual((plan["channels"], plan["stereo_io"]), (2, True))
        # channels 1 / no flag: the plan is the one of a mono unit plus nothing
        a, b = make_plan(ssl_questionnaire()), make_plan(ssl_questionnaire(channels=1), stereo_io=True)
        self.assertEqual(ids(a), ids(b))

    def test_modes_each_get_the_takes(self):
        plan = make_plan(ssl_questionnaire(modes=["A", "B"], channels=2), stereo_io=True)
        for tid in ("hyst", "det", "stereo"):
            self.assertIn(tid + "_a", ids(plan))
            self.assertIn(tid + "_b", ids(plan))

    def test_channels_validation(self):
        for good in (1, 2, "mono", "stereo", "1", "2", None):
            n = we.normalize_questionnaire(ssl_questionnaire(channels=good))
            self.assertIn(n["channels"], (1, 2))
        for bad in (3, 0, "quad", 1.5, True, [2]):
            with self.assertRaises(we.WizardError, msg=repr(bad)):
                we.normalize_questionnaire(ssl_questionnaire(channels=bad))

    def test_plan_command_reads_the_flag(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            q = ssl_questionnaire(channels=2)
            (td / "project.json").write_text(json.dumps({"questionnaire": q, "stereo_io": True}))
            rc, text, res = run_cli("plan", "--questionnaire", str(td / "project.json"), "--out", str(td / "p.json"))
            self.assertEqual(rc, 0, text)
            self.assertIn("stereo", res["take_ids"])
            rc, text, res = run_cli("plan", "--questionnaire", str(td / "project.json"), "--out", str(td / "p.json"),
                                    "--stereo-io", "0")
            self.assertNotIn("stereo", res["take_ids"])
            (td / "project.json").write_text(json.dumps({"questionnaire": q}))
            rc, text, res = run_cli("plan", "--questionnaire", str(td / "project.json"), "--out", str(td / "p.json"))
            self.assertNotIn("stereo", res["take_ids"])
            rc, text, res = run_cli("plan", "--questionnaire", str(td / "project.json"), "--out", str(td / "p.json"),
                                    "--stereo-io", "1")
            self.assertIn("stereo", res["take_ids"])

    def test_library_version_is_4(self):
        self.assertEqual(we.LIBRARY_VERSION, 4)


# ---------------------------------------------------------------------------
# session probes
# ---------------------------------------------------------------------------

class SessionProbeTests(unittest.TestCase):
    def test_the_three_probes_are_made_from_the_reference_model(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            from complens.model import save_params
            save_params(CompressorParams(**UNIT), td / "ref.json")
            rc, text, res = run_cli("make-session-probes", "--model", str(td / "ref.json"), "--out", str(td / "sp"),
                                    "--sr", str(SR_NEW), "--kinds", "hysteresis,detector,stereo_link")
            self.assertEqual(rc, 0, text)
            lib = json.loads((td / "sp" / "library.json").read_text())
            self.assertEqual(lib["library_version"], we.LIBRARY_VERSION)
            self.assertEqual(set(lib["probes"]), {"hysteresis", "detector", "stereo_link"})
            for pid, v in lib["probes"].items():
                self.assertEqual(v["kind"], pid)
                man = json.loads((td / "sp" / v["manifest"]).read_text())
                self.assertIn("markers", man)
                self.assertEqual(man["sample_rate"], SR_NEW)
                self.assertTrue((td / "sp" / v["wav"]).exists())
            self.assertEqual(json.loads((td / "sp" / lib["probes"]["stereo_link"]["manifest"]).read_text())["channels"], 2)
            x, sr = read_wav(td / "sp" / lib["probes"]["stereo_link"]["wav"])
            self.assertEqual(x.shape[1], 2)

    def test_default_kinds_follow_the_plan(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            from complens.model import save_params
            save_params(CompressorParams(**UNIT), td / "reference_model.json")
            plan = make_plan(ssl_questionnaire())
            (td / "plan.json").write_text(json.dumps(plan))
            with mock.patch.object(we, "make_session_probes", return_value={
                    "library": "x", "sample_rate": 1, "probes": [], "pilot_db": None, "size_bytes": 0}) as m:
                rc, text, res = run_cli("make-session-probes", "--project", str(td), "--sr", str(SR_NEW))
                self.assertEqual(rc, 0, text)
                self.assertEqual(m.call_args[0][3], ["dynamics", "attack", "distortion", "hysteresis", "detector"])
                (td / "plan.json").write_text(json.dumps(make_plan(ssl_questionnaire(channels=2), stereo_io=True)))
                run_cli("make-session-probes", "--project", str(td), "--sr", str(SR_NEW))
                self.assertEqual(m.call_args[0][3], ["dynamics", "attack", "distortion", "hysteresis", "detector",
                                                     "stereo_link"])


# ---------------------------------------------------------------------------
# synthetic project
# ---------------------------------------------------------------------------

def render(model: CompressorParams, wav: Path, dst: Path, channels: int = 1, silent_channel: int = -1,
           latency: int = LATENCY) -> None:
    x, sr = read_wav(wav)
    x = x[:, :channels].astype(np.float64)
    y = UniversalCompressor(model, sr, channels).process(x)[0]
    if silent_channel >= 0:
        y[:, silent_channel] = 0.0
    y = np.concatenate([np.zeros((latency, channels)), y, np.zeros((500, channels))])
    write_wav(dst, y, sr, bit_depth=32)


def add_take(project: Path, n: int, tid: str, probe: str, wav: Path, manifest: Path, model: CompressorParams,
             settings: dict, reference: bool = False, channels: int = 1, bypass: bool = False,
             silent: bool = False, silent_channel: int = -1) -> Path:
    d = project / "takes" / f"{n:02d}_{tid}"
    d.mkdir(parents=True, exist_ok=True)
    if silent:
        x, sr = read_wav(wav)
        write_wav(d / "recorded.wav", np.zeros((x.shape[0] + 600, channels)), sr, bit_depth=32)
    elif bypass:
        x, sr = read_wav(wav)
        write_wav(d / "recorded.wav", np.concatenate([np.zeros((LATENCY, 1)), x[:, :1], np.zeros((500, 1))]), sr,
                  bit_depth=32)
    else:
        render(model, wav, d / "recorded.wav", channels, silent_channel)
    (d / "take.json").write_text(json.dumps({
        "id": tid, "probe": probe, "probe_wav": str(wav), "probe_manifest": str(manifest),
        "library_version": 3, "settings": settings, "reference": reference}))
    return d


class Rev8Project:
    """A reference take plus the Revision 8 takes of a unit with a known hysteresis, GR distortion, RMS
    detector and mean stereo link (each take = the plain unit plus one feature)."""

    def __init__(self, root: Path, name: str, takes: tuple[str, ...]):
        self.proj = root / name
        self.proj.mkdir(parents=True)
        self.plain = CompressorParams(**UNIT)
        main_wav, main_json = quick_main_probe(root / "lib" / name / "main")
        self.ref_dir = add_take(self.proj, 1, "ref", "main", main_wav, main_json, self.plain, BASE, reference=True)
        rc, text, _ = run_cli("analyze-take", "--project", str(self.proj), "--take", str(self.ref_dir),
                              "--no-validate")
        assert rc == 0, text
        kinds = [k for k in ("hysteresis", "detector", "stereo_link", "distortion") if
                 {"hysteresis": "hyst", "detector": "det", "stereo_link": "stereo", "distortion": "dist"}[k] in takes]
        self.sp = self.proj / "session_probes" / "gen_1"
        if kinds:
            rc, text, _ = run_cli("make-session-probes", "--model", str(self.proj / "reference_model.json"),
                                  "--out", str(self.sp), "--sr", str(SR_NEW), "--kinds", ",".join(kinds))
            assert rc == 0, text

    def probe(self, kind: str) -> tuple[Path, Path]:
        return self.sp / kind / "probe.wav", self.sp / kind / "probe.json"

    def add(self, tid: str, **kw) -> Path:
        n = 2 + len(list((self.proj / "takes").iterdir()))
        probe = {"hyst": "hysteresis", "det": "detector", "stereo": "stereo_link", "dist_in": "distortion",
                 "dist_out": "distortion"}[tid]
        wav, man = self.probe(probe)
        settings = dict(BASE, compressor="out") if tid == "dist_out" else dict(BASE)
        model = {
            # the hysteresis take is of a unit that also has the RMS detector: finalize fits the detector first
            # (stage a) and then the hysteresis under it, as for one real unit
            "hyst": dataclasses.replace(self.plain, hysteresis_db=H_TRUE, hysteresis_fitted=True,
                                        detector="rms", rms_window_ms=30.0),
            "det": dataclasses.replace(self.plain, detector="rms", rms_window_ms=30.0),
            "stereo": dataclasses.replace(self.plain, stereo_link="mean"),
            "dist_in": dataclasses.replace(self.plain, gr_dist_enabled=True, gr_dist_k2=K2_TRUE, gr_dist_k3=K3_TRUE),
            "dist_out": self.plain,
        }[tid]
        kw.setdefault("channels", 2 if tid == "stereo" else 1)
        kw.setdefault("bypass", tid == "dist_out")
        return add_take(self.proj, n, tid, probe, wav, man, model, settings, **kw)

    def finalize(self, *extra: str) -> tuple[int, str, dict]:
        return run_cli("finalize", "--project", str(self.proj), "--no-validate", "--no-fit", *extra)

    def summary(self) -> dict:
        return json.loads((self.proj / "deliverables" / "summary.json").read_text())

    def model(self) -> dict:
        return json.loads((self.proj / "deliverables" / "model.json").read_text())

    def report(self) -> str:
        return (self.proj / "deliverables" / "report.html").read_text(encoding="utf-8")


def section(html: str, title: str) -> str:
    a = html.index(f"<h2>{title}</h2>")
    b = html.find("<h2>", a + 4)
    return html[a:b if b > 0 else len(html)]


def out_root() -> Path:
    base = os.environ.get("COMPLENS_REV8_OUT")
    if base:
        p = Path(base)
        p.mkdir(parents=True, exist_ok=True)
        return p
    return Path(tempfile.mkdtemp(prefix="rev8_"))


class FinalizeRev8Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = out_root()
        cls.full = Rev8Project(cls.root, "full", ("hyst", "det", "stereo", "dist"))
        for tid in ("hyst", "det", "stereo", "dist_in", "dist_out"):
            cls.full.add(tid)
        cls.t0 = time.time()
        cls.rc, cls.text, cls.res = cls.full.finalize()
        cls.wall = time.time() - cls.t0
        print(f"\nfinalize with the four Revision 8 stages: {cls.wall:.0f} s (output in {cls.root})")

    @classmethod
    def tearDownClass(cls):
        if not os.environ.get("COMPLENS_REV8_OUT"):
            shutil.rmtree(cls.root, ignore_errors=True)

    def test_finalize_succeeds_and_takes_are_ok(self):
        self.assertEqual(self.rc, 0, self.text)
        s = self.full.summary()
        for r in s["takes"]:
            self.assertTrue(r["ok"], r)
        probes = {r["probe"] for r in s["takes"]}
        self.assertTrue({"hysteresis", "detector", "stereo_link", "distortion"} <= probes)
        self.assertTrue(s["export"]["ok"])

    def test_hysteresis_recovered(self):
        h = self.full.summary()["hysteresis"]
        self.assertTrue(h["measured"], h)
        self.assertTrue(h["significant"] and h["applied"], h)
        self.assertAlmostEqual(h["h_db"], H_TRUE, delta=0.6)
        self.assertLess(h["error_db"], 0.5 * h["error_at_zero_db"])
        m = self.full.model()
        self.assertAlmostEqual(m["hysteresis_db"], h["h_db"], places=6)
        self.assertTrue(m["hysteresis_fitted"])
        print("hysteresis: true", H_TRUE, "fitted", round(h["h_db"], 3), "apparent", h["apparent_db"])

    def test_detector_recovered(self):
        d = self.full.summary()["detector"]
        self.assertTrue(d["measured"], d)
        self.assertTrue(d["improved"], d)
        self.assertEqual(d["applied"].get("detector"), "rms")
        self.assertEqual(d["applied"].get("rms_window_ms"), 30.0)
        m = self.full.model()
        self.assertEqual((m["detector"], m["rms_window_ms"]), ("rms", 30.0))
        print("detector:", d["applied"], "error", d["error_current"], "->", d["error_best"])

    def test_gr_distortion_recovered(self):
        g = self.full.summary()["gr_distortion"]
        self.assertTrue(g["measured"], g)
        self.assertTrue(g["bypass_used"])
        self.assertTrue(g["enabled"], g)
        m = self.full.model()
        self.assertTrue(m["gr_dist_enabled"])
        for got, true in ((m["gr_dist_k2"], K2_TRUE), (m["gr_dist_k3"], K3_TRUE)):
            for G in (5.0, 10.0):          # compare c(G) rather than the correlated coefficients
                cg = got[0] * G + got[1] * G * G
                ct = true[0] * G + true[1] * G * G
                self.assertAlmostEqual(cg / ct, 1.0, delta=0.35, msg=f"{got} vs {true} at G={G}")
        print("gr_dist: k2", m["gr_dist_k2"], "k3", m["gr_dist_k3"], "explained", g["explained"])

    def test_stereo_link_recovered(self):
        s = self.full.summary()["stereo_link"]
        self.assertTrue(s["measured"] and s["valid"], s)
        self.assertEqual(s["detected"], "mean")
        self.assertFalse(s["ambiguous"])
        self.assertEqual(s["applied"], "mean")
        self.assertEqual(self.full.model()["stereo_link"], "mean")
        print("stereo:", s["detected"], "margin", s["margin_db"], "errors", s["errors"])

    def test_report_sections(self):
        html = self.full.report()
        for h2 in ("Detector response", "Hysteresis", "GR distortion", "Stereo link"):
            self.assertIn(f"<h2>{h2}</h2>", html)
            self.assertLess(html.index(f"<h2>{h2}</h2>"), html.index("<h2>Model</h2>"))
        self.assertEqual(html.count("badge'>measured"), 4)
        for h2 in ("Detector response", "Hysteresis", "GR distortion", "Stereo link"):
            self.assertNotIn("not measured", section(html, h2), h2)
        for needle in ("measured |H|", "fitted h", "quadrature residual", "detected link", "explained fraction",
                       "Apparent loop of the main-probe staircase"):
            self.assertIn(needle, html)
        self.assertTrue((self.full.proj / "deliverables" / "refine" / "gr_distortion_fit.json").exists())

    def test_progress_lines(self):
        prog = [ln for ln in self.text.splitlines() if ln.startswith("PROGRESS ")]
        stages = [ln.split(" ")[1] for ln in prog]
        self.assertIn("refine", stages)
        refine = [ln for ln in prog if ln.startswith("PROGRESS refine ")]
        for label in ("detector response", "GR distortion", "hysteresis", "stereo link"):
            self.assertTrue(any(label in ln for ln in refine), label)
        last = -1.0
        for ln in prog:
            f = float(ln.split(" ")[2])
            self.assertGreaterEqual(f, last - 1e-9, ln)
            last = f

    @staticmethod
    def strip_analog(m: dict) -> dict:      # without a project.json every finalize draws a new analogue stereo seed
        return {k: v for k, v in m.items() if not k.startswith("analog_")}

    def test_zz_second_finalize_uses_the_json_cache(self):
        cache = self.full.proj / "cache" / "fits"
        files = sorted(cache.glob("rev8_*.json"))
        self.assertEqual({f.name.split("_")[1] for f in files}, {"detector", "grdist", "hyst"})
        for f in files:
            d = json.loads(f.read_text())                   # JSON, never pickle
            self.assertEqual(set(d), {"version", "key", "result"})
        before = self.strip_analog(self.full.model())
        t0 = time.time()
        rc, text, _ = self.full.finalize()
        self.assertEqual(rc, 0, text)
        self.assertGreaterEqual(text.count(": cached"), 3, text)
        self.assertLess(time.time() - t0, 0.8 * self.wall)
        self.assertEqual(self.strip_analog(self.full.model()), before)
        # a changed input (the model) misses the cache, --refit ignores it
        rc, text, _ = self.full.finalize("--refit")
        self.assertEqual(text.count(": cached"), 0, text)
        self.assertEqual(self.strip_analog(self.full.model()), before)


class Rev8RobustnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = out_root()

    @classmethod
    def tearDownClass(cls):
        if not os.environ.get("COMPLENS_REV8_OUT"):
            shutil.rmtree(cls.root, ignore_errors=True)

    def test_old_project_without_the_new_takes_is_unchanged(self):
        p = Rev8Project(self.root, "old", ())
        rc, text, res = p.finalize()
        self.assertEqual(rc, 0, text)
        s = p.summary()
        for k in ("detector", "hysteresis", "gr_distortion", "stereo_link"):
            self.assertFalse(s[k]["measured"], k)
            self.assertIn("not measured", s[k]["note"], k)
        m = p.model()
        self.assertEqual((m["hysteresis_db"], m["hysteresis_fitted"], m["gr_dist_enabled"], m["stereo_link"]),
                         (0.0, False, False, "max"))
        self.assertEqual((m["detector"], m["gr_dist_k2"], m["gr_dist_k3"]), (
            json.loads((p.proj / "reference_model.json").read_text())["detector"], [0.0, 0.0], [0.0, 0.0]))
        html = p.report()
        for h2 in ("Detector response", "Hysteresis", "GR distortion", "Stereo link"):
            self.assertIn("not measured", section(html, h2), h2)
        self.assertNotIn("badge'>measured", html)
        self.assertFalse(any(ln.startswith("PROGRESS refine") for ln in text.splitlines()))
        self.assertFalse((p.proj / "deliverables" / "refine").exists())
        self.assertFalse(list((p.proj / "cache").glob("fits/rev8_*")) if (p.proj / "cache").exists() else [])
        self.assertTrue(s["export"]["ok"])

    def test_invalid_takes_are_reported_not_fatal(self):
        p = Rev8Project(self.root, "bad", ("hyst", "det", "stereo"))
        d_h = p.add("hyst", silent=True)
        d_d = p.add("det", silent=True)
        d_s = p.add("stereo", silent_channel=1)         # the right channel is not patched
        for d, probe, needle in ((d_h, "hysteresis", "no signal"), (d_d, "detector", "no signal"),
                                 (d_s, "stereo_link", "no signal")):
            rc, text, res = run_cli("analyze-take", "--project", str(p.proj), "--take", str(d), "--no-validate")
            self.assertEqual(rc, 2, text)
            s = json.loads((d / "analysis" / "take_summary.json").read_text())
            self.assertFalse(s["ok"], probe)
            self.assertTrue(any(needle in r for r in s["reasons"]), (probe, s["reasons"]))
            self.assertEqual(s["probe"], probe)
        rc, text, res = p.finalize()
        self.assertEqual(rc, 0, text)
        s = p.summary()
        self.assertTrue(s["export"]["ok"])
        for k in ("detector", "hysteresis", "stereo_link"):
            self.assertFalse(s[k]["measured"], k)
            self.assertIn("failed", s[k]["note"], s[k])
            self.assertIn("no signal", s[k]["note"], s[k])
        self.assertEqual(p.model()["stereo_link"], "max")
        for h2 in ("Detector response", "Hysteresis", "Stereo link"):
            self.assertIn("not measured", section(p.report(), h2), h2)

    def test_a_failing_stage_never_stops_the_export(self):
        p = Rev8Project(self.root, "boom", ("hyst", "det"))
        p.add("hyst")
        p.add("det")
        with mock.patch.object(we, "_rev8_hysteresis", side_effect=RuntimeError("boom")):
            rc, text, res = p.finalize()
        self.assertEqual(rc, 0, text)
        s = p.summary()
        self.assertTrue(s["export"]["ok"])
        self.assertTrue(s["hysteresis"]["measured"])
        self.assertIn("boom", s["hysteresis"]["error"])
        self.assertIn("<span class='badge'>failed</span>", p.report())
        self.assertTrue(s["detector"]["measured"] and "error" not in s["detector"])      # the others still ran
        self.assertEqual(p.model()["hysteresis_db"], 0.0)
        self.assertIn("hysteresis failed: RuntimeError: boom", text)

    def test_stereo_ambiguous_keeps_the_default(self):
        p = Rev8Project(self.root, "amb", ("stereo",))
        d = p.add("stereo")
        rc, text, _ = run_cli("analyze-take", "--project", str(p.proj), "--take", str(d), "--no-validate")
        self.assertEqual(rc, 0, text)
        fp = d / "analysis" / "stereo_link.json"
        res = json.loads(fp.read_text())
        res["ambiguous"] = True
        res.get("classification", {}).get("all", {})["ambiguous"] = True
        fp.write_text(json.dumps(res))
        rc, text, _ = p.finalize()
        self.assertEqual(rc, 0, text)
        s = p.summary()["stereo_link"]
        self.assertTrue(s["measured"] and s["ambiguous"])
        self.assertIsNone(s["applied"])
        self.assertEqual(p.model()["stereo_link"], "max")
        self.assertIn("ambiguous", s["note"])
        self.assertIn("<h2>Stereo link</h2>", p.report())


if __name__ == "__main__":
    unittest.main()
