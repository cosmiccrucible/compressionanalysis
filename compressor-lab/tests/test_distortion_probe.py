"""Round trip of the distortion probe: a synthetic unit (input-stage nonlinearity, a gain
element that follows the static GR and adds GR-proportional harmonics at its own phase,
output-stage nonlinearity), a take with markers / latency / noise, split-session,
analyze-distortion with a bypass take (unittest, numpy only)."""

from __future__ import annotations

import contextlib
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

from complens.audio import read_wav, write_wav  # noqa: E402
from complens.cli import main as cli_main  # noqa: E402
from complens.distortion_probe import (SETTLE_GUARD_S, DistortionConfig, coherent,  # noqa: E402
                                       build_distortion_probe, window_plan,
                                       write_distortion_probe)
from complens.model import CompressorParams, save_params  # noqa: E402

SR = 48000
LAT = 91.3
BASE = CompressorParams(threshold_db=-29.0, ratio=6.5, knee_db=0.0, detector="peak",
                        release_ms=100.0, release_mode="single")
# input stage x + A2 x^2 + A3 x^3, output stage likewise; the gain element adds
# GR_dB * (C2 rot(v^2, PH2) + C3 rot(v^3, PH3)) (v = signal after the gain)
A2, A3, O2, O3 = 2e-3, 2e-3, 2e-3, 3e-3
C2, C3, PH2, PH3 = 0.03, 0.2, 0.7, -1.1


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


def pedestal(manifest: dict, ci: int) -> float:
    """GR the static curve already shows 4 dB below the threshold (not real compression)."""
    return next(s["predicted_gr_db"] for s in manifest["segments"]
                if s["kind"] == "stair_step" and s["carrier_index"] == ci and s["rel_threshold_db"] == -4)


def gr_envelope(manifest: dict, n: int, element: bool = False) -> np.ndarray:
    """Predicted GR (dB) per sample with the probe's raised-cosine level transitions;
    element=True: the part above the pedestal (what the gain element acts on)."""
    ramp = int(round(manifest["config"]["ramp_s"] * SR))
    w = 0.5 - 0.5 * np.cos(np.pi * np.arange(ramp) / ramp)
    gr = np.zeros(n)
    prev = 0.0
    for s in manifest["segments"]:
        if s["kind"] == "carrier_gap":
            prev = 0.0
        if s["kind"] != "stair_step":
            continue
        v = s["predicted_gr_db"]
        if element:
            v = max(v - pedestal(manifest, s["carrier_index"]), 0.0)
        a = int(round(s["start"] * SR))
        b = int(round((s["start"] + s["duration"]) * SR))
        gr[a:b] = v
        gr[a:a + ramp] = prev + (v - prev) * w
        prev = v
    return gr


def simulate(x: np.ndarray, manifest: dict, element: bool) -> tuple[np.ndarray, np.ndarray]:
    """(output, element term at the output) of the synthetic unit; element False = bypass."""
    x = x[:, 0]
    y1 = x + A2 * x ** 2 + A3 * x ** 3
    gr = gr_envelope(manifest, x.size)
    if element:
        gre = gr_envelope(manifest, x.size, element=True)
        v = y1 * 10.0 ** (-gr / 20.0)
        e = gre * (C2 * _rot(v ** 2, PH2) + C3 * _rot(v ** 3, PH3))
    else:
        v = y1
        e = np.zeros_like(v)
    z = v + e
    return z + O2 * z ** 2 + O3 * z ** 3, e


def impair(y: np.ndarray, noise_db: float, lat: float = LAT, seed: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = y.shape[0] + 3 * SR
    t = np.arange(n) - lat
    z = np.interp(t, np.arange(y.shape[0]), y, left=0.0, right=0.0)
    z += 10 ** (noise_db / 20.0) * rng.standard_normal(n)
    return z[:, None]


class DistortionProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.probe_dir = cls.dir / "01_distortion"
        _, cls.man_path, cls.man = write_distortion_probe(cls.probe_dir, BASE)
        cls.probe, _ = read_wav(cls.probe_dir / "probe.wav")
        cls.y_in, cls.elem = simulate(cls.probe, cls.man, True)
        cls.y_by, _ = simulate(cls.probe, cls.man, False)
        cls.cache: dict = {}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    # -- helpers --------------------------------------------------------------
    def session(self, name: str, y: np.ndarray, noise_db: float, seed: int, lat: float = LAT) -> Path:
        sess = self.dir / name
        (sess / "01_distortion").mkdir(parents=True)
        for f in ("probe.wav", "probe.json"):
            (sess / "01_distortion" / f).write_bytes((self.probe_dir / f).read_bytes())
        take = np.concatenate([np.zeros((int(3.1 * SR), 1)), impair(y, noise_db, lat=lat, seed=seed),
                               np.zeros((4 * SR, 1))])
        write_wav(sess / "session_take.wav", take, SR)
        self.assertEqual(run_cli("split-session", str(sess / "session_take.wav"),
                                 "--session-dir", str(sess)), 0)
        report = json.loads((sess / "split_report.json").read_text())
        self.assertEqual(report["order"], ["01_distortion"])
        return sess

    def analyze(self, noise_db: float):
        if noise_db in self.cache:
            return self.cache[noise_db]
        s_in = self.session(f"in_{-noise_db:g}", self.y_in, noise_db, 4)
        s_by = self.session(f"by_{-noise_db:g}", self.y_by, noise_db, 5, lat=LAT + 0.5)   # mismatched fractional latency
        mp = self.dir / "model.json"
        save_params(BASE, mp)
        out = s_in / "01_distortion" / "analysis"
        self.assertEqual(run_cli("analyze-distortion", str(s_in / "01_distortion" / "probe.wav"),
                                 str(s_in / "01_distortion" / "recorded.wav"), "--out", str(out),
                                 "--bypass", str(s_by / "01_distortion" / "recorded.wav"),
                                 "--model", str(mp)), 0)
        res = json.loads((out / "distortion.json").read_text())
        self.assertTrue((out / "distortion_report.md").exists())
        self.cache[noise_db] = res
        return res

    def truth(self, carrier_index: int) -> list[float]:
        """Element THD (dB re the compressed output fundamental) per step, from the
        element term alone."""
        f = self.man["config"]["carriers_hz"][carrier_index]
        p, n, nh = window_plan(f, SR, 1.0, self.man["config"]["window_s"])
        out = []
        for s in self.man["segments"]:
            if s["kind"] != "stair_step" or s["carrier_index"] != carrier_index:
                continue
            end = int(round((s["start"] + s["duration"] - SETTLE_GUARD_S) * SR))
            ce = coherent(self.elem[end - n:end], p, nh)["c"]
            cy = coherent(self.y_in[end - n:end], p, nh)
            rss = float(np.sqrt(np.sum(np.abs(ce[1:]) ** 2)))
            out.append(20 * np.log10(max(rss / cy["a1"], 1e-12)))
        return out

    # -- tests ----------------------------------------------------------------
    def test_probe_plan_and_manifest(self):
        m = self.man
        self.assertEqual(m["probe_type"], "distortion")
        self.assertTrue(85.0 < m["duration"] < 125.0, m["duration"])
        self.assertLess(m["peak_dbfs"], -1.0)
        self.assertEqual(sum(1 for s in m["segments"] if s["kind"] == "carrier_gap"), 1)
        self.assertEqual([c["freq_hz"] for c in m["plan"]["carriers"]], [100.0, 1000.0])
        for c in m["plan"]["carriers"]:
            st = c["steps"]
            thr = c["threshold_level_db"]
            self.assertAlmostEqual(st[0]["level_db"], thr - 30, delta=0.01)
            for s in st:
                self.assertLessEqual(s["level_db"], -4.0)
            rel = [s["rel_threshold_db"] for s in st]
            self.assertTrue(all(b - a in (1, 2) for a, b in zip(rel, rel[1:])))
            fine = [s for s in st if s["region"] == "fine"]
            self.assertEqual(fine[0]["rel_threshold_db"], -3)
            self.assertTrue(5.0 <= fine[-1]["predicted_gr_db"] <= 7.5)
            self.assertTrue(all(b - a == 1 for a, b in zip([s["rel_threshold_db"] for s in fine],
                                                           [s["rel_threshold_db"] for s in fine][1:])))
            self.assertAlmostEqual(st[-1]["predicted_gr_db"], 14.0, delta=1.0)
            self.assertTrue(all(b["predicted_gr_db"] >= a["predicted_gr_db"] - 1e-6
                                for a, b in zip(st, st[1:])))
        steps = [s for s in m["segments"] if s["kind"] == "stair_step"]
        self.assertEqual(steps[0]["duration"], 1.5)
        # phase-continuous: no jump larger than the carrier slope inside a carrier
        a, _ = build_distortion_probe(BASE)
        d = np.abs(np.diff(a[:, 0]))
        self.assertLess(float(d.max()), 0.07)

    def test_method2_does_not_extrapolate_a_non_power_law_harmonic(self):
        # constant-ABSOLUTE H5 (crossover-like, relative value falls with level) plus a
        # memoryless H2, no GR-element distortion: m2 must not report large THD
        from complens.distortion_probe import method2
        c = self.man["plan"]["carriers"][0]
        steps = []
        for s in c["steps"]:
            a1 = np.sqrt(2) * 10 ** (s["level_db"] / 20)
            h = np.zeros(10, complex)
            h[4] = 3e-6 / a1 * np.exp(0.4j)
            h[1] = 1e-3 * (a1 / 0.02)
            steps.append({"step": s["step"], "level_db": s["level_db"],
                          "rel_threshold_db": s["rel_threshold_db"], "gr_db": s["predicted_gr_db"],
                          "h_re": list(h.real), "h_im": list(h.imag),
                          "noise_abs_h": list(1e-6 * np.ones(10)), "a1": a1,
                          "floor_db": 20 * np.log10(3e-6 / a1)})
        out, info = method2(steps)
        self.assertEqual(info["harmonic_mode"][4], "held")
        self.assertEqual(info["harmonic_mode"][1], "extrapolated")
        for s, o in zip(steps, out):
            self.assertTrue(o["flagged"] or o["thd_db"] < -70, (s["step"], o["thd_db"]))

    def test_method2_held_harmonic_and_real_element_h3(self):
        # constant-absolute H5 (held) plus a real GR-element H3 growing with GR: the H3 is
        # not flagged above threshold and is recovered; no floor inflation from the held H5
        from complens.distortion_probe import method2
        c = self.man["plan"]["carriers"][0]
        steps, truth = [], []
        for s in c["steps"]:
            a1 = np.sqrt(2) * 10 ** (s["level_db"] / 20)
            egr = max(s["predicted_gr_db"] - 0.8, 0.0)
            h = np.zeros(10, complex)
            h[4] = 3e-6 / a1 * np.exp(0.4j)
            h[2] = 1e-2 * egr / 10 * np.exp(1j)
            truth.append(1e-2 * egr / 10)
            steps.append({"step": s["step"], "level_db": s["level_db"],
                          "rel_threshold_db": s["rel_threshold_db"], "gr_db": s["predicted_gr_db"],
                          "h_re": list(h.real), "h_im": list(h.imag),
                          "noise_abs_h": list(1e-6 * np.ones(10)), "a1": a1,
                          "floor_db": 20 * np.log10(3e-6 / a1)})
        out, info = method2(steps)
        self.assertEqual(info["harmonic_mode"][4], "held")
        for s, o, t in zip(steps, out, truth):
            if s["rel_threshold_db"] >= 3:
                self.assertFalse(o["flagged"], (s["step"], o["floor_db"]))
                self.assertAlmostEqual(o["thd_db"], 20 * np.log10(t), delta=1.0, msg=str(s["step"]))
                self.assertIsNotNone(s["m2_upper_bound_db"])

    def test_default_round_trip_both_methods(self):
        res = self.analyze(-90.0)
        self.assertTrue(res["markers"]["found"])
        for ci, c in enumerate(res["carriers"]):
            truth = self.truth(ci)
            self.assertAlmostEqual(c["bypass"]["rested_gain_diff_db"], 0.0, delta=0.05)
            self.assertAlmostEqual(c["bypass"]["gain_db_mean"], 0.0, delta=0.1)
            checked = 0
            for s, t in zip(c["steps"], truth):
                self.assertAlmostEqual(s["gr_db"], s["predicted_gr_db"], delta=0.15)
                self.assertAlmostEqual(s["gr_db"], s["model_gr_db"], delta=0.15)
                egr = s["predicted_gr_db"] - pedestal(self.man, ci)    # GR the element acts on
                if egr < 0.01:
                    # no GR: the element adds nothing; whatever is left is far below
                    # the THD at 6 dB GR (or flagged as noise)
                    for key in ("m1_in", "m1_out", "m2"):
                        m = s[key]
                        self.assertTrue(m["flagged"] or m["thd_db"] < truth[-8] - 20, (key, s["step"], m["thd_db"]))
                    continue
                for key in ("m1_in", "m1_out", "m2"):
                    m = s[key]
                    if egr >= 1.0:
                        self.assertFalse(m["flagged"], (key, s["step"]))
                    if not m["flagged"]:
                        self.assertAlmostEqual(m["thd_db"], t, delta=2.0,
                                               msg=f"{key} carrier {c['freq_hz']} step {s['step']} GR {s['gr_db']}")
                if egr >= 1.0:
                    self.assertAlmostEqual(s["m1_in"]["thd_db"], t, delta=1.0)
                    checked += 1
            self.assertGreaterEqual(checked, 10)
            # H2 amplitude and phase of the element recovered (method 1, input reference)
            top = c["steps"][-1]
            f = c["freq_hz"]
            p, n, nh = window_plan(f, SR, 1.0, 1.0)
            seg = [q for q in self.man["segments"] if q["kind"] == "stair_step"
                   and q["carrier_index"] == ci][-1]
            end = int(round((seg["start"] + seg["duration"] - SETTLE_GUARD_S) * SR))
            ce = coherent(self.elem[end - n:end], p, nh)["c"]
            cy = coherent(self.y_in[end - n:end], p, nh)
            h_true = ce[1] * (np.conj(cy["c"][0]) / cy["a1"]) ** 2 / cy["a1"]
            h_meas = top["m1_in"]["h_re"][1] + 1j * top["m1_in"]["h_im"][1]
            self.assertLess(abs(h_meas - h_true), 0.1 * abs(h_true))

    def test_straddle_shows_step_at_threshold(self):
        res = self.analyze(-90.0)
        for c in res["carriers"]:
            below = [s for s in c["steps"] if s["rel_threshold_db"] <= -4]
            above = [s for s in c["steps"] if s["rel_threshold_db"] >= 3]
            hi = min(s["m2"]["thd_db"] for s in above)
            for s in below:
                m = s["m2"]
                self.assertTrue(m["flagged"] or m["thd_db"] < hi - 15, (c["freq_hz"], s["step"]))
            self.assertTrue(c["m2_fit"]["fit_steps"])

    def test_noise_floor_flag(self):
        res = self.analyze(-62.0)
        for ci, c in enumerate(res["carriers"]):
            first, last = c["steps"][0], c["steps"][-1]
            self.assertFalse(first["above_floor"])           # THD of the quietest step is noise
            self.assertTrue(last["above_floor"])
            self.assertTrue(first["m1_in"]["flagged"] and first["m2"]["flagged"])
            self.assertFalse(last["m1_in"]["flagged"])
            self.assertFalse(last["m2"]["flagged"])
            # at the floor level the noise is far above the clean-run floor
            clean = self.analyze(-90.0)["carriers"][ci]["steps"][0]["floor_db"]
            self.assertGreater(first["floor_db"], clean + 20)
            self.assertAlmostEqual(last["m1_in"]["thd_db"], self.truth(ci)[-1], delta=2.0)

    def test_distortion_vs_release_on_main_like_probe(self):
        # a small main-probe-like manifest with sc_tone segments, rendered with a
        # clipper whose THD is known (no compressor): THD per tone, per "release" folder
        from complens.markers import add_markers
        segs, parts, pos = [], [], 0
        for f in (40.0, 160.0, 630.0):
            n = int(0.75 * SR)
            x = 0.1 * np.sin(2 * np.pi * f * np.arange(n) / SR)
            segs.append({"id": f"sc_tone_{len(segs)}", "kind": "sc_tone", "start": pos / SR,
                         "duration": 0.75, "level_db": -23.0, "freq_hz": f})
            parts.append(x)
            pos += n
            g = np.zeros(int(2.0 * SR))
            segs.append({"id": f"gap_{len(segs)}", "kind": "gap", "start": pos / SR,
                         "duration": 2.0, "level_db": None})
            parts.append(g)
            pos += g.size
        audio = np.concatenate(parts)[:, None]
        man = {"version": 1, "kind": "complens_probe", "sample_rate": SR, "channels": 1,
               "duration": audio.shape[0] / SR, "segments": segs}
        audio, man = add_markers(audio, man, SR)
        dirs = []
        for rel, k3 in (("0.1", 0.2), ("1.2", 0.02)):
            d = self.dir / f"rel_{rel}" / "01_main"
            d.mkdir(parents=True)
            write_wav(d / "probe.wav", audio, SR)
            (d / "probe.json").write_text(json.dumps(man))
            (d / "settings.json").write_text(json.dumps({"release_ms": float(rel) * 1000}))
            y = audio[:, 0] - k3 * audio[:, 0] ** 3   # cubic: H3 only
            write_wav(d / "recorded.wav", impair(y, -95.0, seed=9), SR)
            dirs.append(str(d.parent))
        out = self.dir / "vr"
        self.assertEqual(run_cli("distortion-vs-release", *dirs, "--out", str(out)), 0)
        res = json.loads((out / "distortion_vs_release.json").read_text())
        self.assertTrue((out / "distortion_vs_release.md").exists())
        self.assertEqual([r["release_ms"] for r in res["runs"]], [100.0, 1200.0])
        for r in res["runs"]:
            self.assertEqual([t["freq_hz"] for t in r["tones"]], [40.0, 160.0, 630.0])
        a, b = (r["tones"][0] for r in res["runs"])
        # cubic term k3 x^3 on an amplitude-0.1 sine: H3 = k3 * 0.01 / 4 relative
        self.assertAlmostEqual(a["thd_db"], 20 * np.log10(0.2 * 0.01 / 4), delta=0.5)
        self.assertAlmostEqual(b["thd_db"], 20 * np.log10(0.02 * 0.01 / 4), delta=0.5)

    def test_session_discovery_finds_distortion(self):
        from complens.cli import _session_entries
        d = self.dir / "disc"
        for sub in ("01_main", "01_attack", "01_distortion"):
            (d / sub).mkdir(parents=True)
            (d / sub / "probe.wav").write_bytes(b"x")
            (d / sub / "probe.json").write_text("{}")
        self.assertEqual([e[0] for e in _session_entries(d)], ["01_main", "01_attack", "01_distortion"])


if __name__ == "__main__":
    unittest.main()
