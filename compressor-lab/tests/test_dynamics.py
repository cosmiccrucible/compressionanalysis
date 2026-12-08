"""Tests for the dynamics probe and its analyser (unittest, numpy only)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from complens.audio import write_wav  # noqa: E402
from complens.dynamics import (_burst_stats, analyze_dynamics, attack_times,  # noqa: E402
                               fingerprints, lockin_window, nnls, recovery_times,
                               save_dynamics)
from complens.dynamics_probe import (DynamicsConfig, DynamicsProbeBuilder,  # noqa: E402
                                     LevelPlanner, build_dynamics_probe)
from complens.model import CompressorParams, UniversalCompressor  # noqa: E402

SR = 48000


def short_config(**kw) -> DynamicsConfig:
    base = dict(depths=(6.0, 12.0), durations=(0.05, 0.2, 1.0), mid_depth=6.0, deep_depth=12.0,
                gaps_s=(0.5,), hard_burst_s=1.0, trains=((3, 0.2, 0.3),),
                step_deep_s=0.5, step_mid_s=0.8, bed_s=3.0, carrier_cells_hz=(100.0, 5000.0),
                carrier_burst_s=0.3, random_s=3.0, initial_rest_s=4.0, rest_s=2.0,
                ref_tail_s=1.0, tail_s=3.0, end_tail_s=1.0, channels=1)
    base.update(kw)
    return DynamicsConfig(**base)


def base_params(**kw) -> CompressorParams:
    d = dict(threshold_db=-24.0, ratio=4.0, knee_db=6.0, detector="peak",
             detector_release_ms=5.0, attack_ms=5.0, release_ms=100.0, release_mode="single")
    d.update(kw)
    return CompressorParams(**d)


MODELS = {
    "single_100ms": dict(release_mode="single", release_ms=100.0),
    "dual_50ms_2s": dict(release_mode="dual", release_fast_ms=50.0, release_slow_ms=2000.0,
                         release_fast_fraction=0.5),
    "auto_60ms_2s": dict(release_mode="auto", release_fast_ms=60.0, release_slow_ms=2000.0,
                         release_memory_ms=500.0, release_auto_depth=0.8),
    "program_taus": dict(release_mode="program", release_ms=100.0,
                         release_taus_ms=[[0.0, 40.0], [6.0, 100.0], [12.0, 300.0],
                                          [18.0, 600.0]]),
}


def transition_samples(manifest: dict) -> np.ndarray:
    sr = manifest["sample_rate"]
    out = []
    for s in manifest["segments"]:
        a = int(round(s["start"] * sr))
        out.append(a)
        for p in s.get("peaks", []):
            pa = a + int(round(p["offset_s"] * sr))
            out += [pa, pa + int(round(p["duration_s"] * sr))]
        for p in s.get("pieces", []):
            out.append(a + int(round(p["offset_s"] * sr)))
    return np.unique(np.asarray(out, dtype=np.int64))


def render(params: CompressorParams, audio: np.ndarray, sr: int):
    comp = UniversalCompressor(params, sr, 1)
    y, gr = comp.process(audio[:, :1].astype(np.float64), record_gr=True)
    return y[:, 0], gr[:, 0]


def compare_extraction(result: dict, manifest: dict, gr_model: np.ndarray) -> dict:
    """Extracted envelope points vs the model's recorded per-sample GR.

    Points within max(5 ms, lock-in window) after a level transition, and within half a
    lock-in window before one, are excluded.
    Cells at carriers >= 1 kHz are compared against the raw per-sample GR ("main").
    The 100 Hz cell is reported separately: the model's per-sample GR ripples at the
    carrier rate there, so it is compared against the GR averaged over the window.
    """
    sr = manifest["sample_rate"]
    trans = transition_samples(manifest)
    groups = {"main": [], "low": [], "low_smoothed": []}
    per_cell = {}
    for cell in result["cells"]:
        env = cell.get("envelope")
        if not env:
            continue
        w = lockin_window(cell["carrier_hz"], sr)
        n = np.round((env["t0_abs_s"] + np.asarray(env["t_s"])) * sr).astype(np.int64)
        ext = np.array([np.nan if v is None else v for v in env["gr_db"]])
        k = np.searchsorted(trans, n, side="right") - 1
        since = np.where(k >= 0, n - trans[np.clip(k, 0, None)], 10 ** 9)
        j = np.searchsorted(trans, n, side="left")
        until = np.where(j < trans.size, trans[np.clip(j, 0, trans.size - 1)] - n, 10 ** 9)
        # the centred lock-in window also smears a transition w/2 samples backwards
        ok = np.isfinite(ext) & (since >= max(int(0.005 * sr), w)) & (until > w // 2)
        nn = np.clip(n, 0, gr_model.size - 1)
        e = (ext - gr_model[nn])[ok]
        if cell["carrier_hz"] >= 1000.0:
            groups["main"].append(e)
        else:
            c = np.concatenate(([0.0], np.cumsum(gr_model)))
            lo = np.clip(nn - w // 2, 0, gr_model.size)
            hi = np.clip(nn - w // 2 + w, 0, gr_model.size)
            sm = (c[hi] - c[lo]) / np.maximum(hi - lo, 1)
            groups["low"].append(e)
            groups["low_smoothed"].append((ext - sm)[ok])
        per_cell[cell["cell"]] = float(np.sqrt(np.mean(e ** 2))) if e.size else float("nan")
    out = {"per_cell_rmse": per_cell}
    for key, lst in groups.items():
        if lst:
            e = np.concatenate(lst)
            out[key] = {"rmse_db": float(np.sqrt(np.mean(e ** 2))),
                        "max_abs_db": float(np.max(np.abs(e))), "points": int(e.size)}
    out["rmse_db"] = out["main"]["rmse_db"]
    out["max_abs_db"] = out["main"]["max_abs_db"]
    return out


def model_t50(cell: dict, manifest: dict, gr_model: np.ndarray) -> tuple:
    sr = manifest["sample_rate"]
    seg = next(s for s in manifest["segments"] if s["id"] == cell["principal"])
    b = int(round((seg["start"] + seg["duration"]) * sr))
    ms = lambda v: int(round(v * 0.001 * sr))
    g_end = float(np.mean(gr_model[b - ms(5):b - ms(1.5)]))
    after = gr_model[b:b + int(round(cell["recovery_window_s"] * sr))]
    return recovery_times(after, sr, g_end), g_end


def run_model(params: CompressorParams, cfg: DynamicsConfig, workdir: Path):
    audio, manifest = build_dynamics_probe(cfg, params)
    y, gr = render(params, audio, SR)
    wav = workdir / "probe.wav"
    proc = workdir / "processed.wav"
    mj = workdir / "dynamics.json"
    write_wav(wav, audio[:, :1], SR)
    write_wav(proc, y[:, None], SR)
    mj.write_text(json.dumps(manifest), encoding="utf-8")
    result = analyze_dynamics(wav, proc, mj)
    return audio, manifest, result, gr


class ProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = short_config(channels=2)
        cls.audio, cls.manifest = build_dynamics_probe(cls.cfg)

    def test_deterministic(self):
        a2, m2 = build_dynamics_probe(short_config(channels=2))
        self.assertTrue(np.array_equal(self.audio, a2))
        self.assertEqual(json.dumps(self.manifest, sort_keys=True), json.dumps(m2, sort_keys=True))
        a3, _ = build_dynamics_probe(short_config(channels=2, seed=7))
        self.assertFalse(a3.shape == self.audio.shape and np.array_equal(a3, self.audio))

    def test_stereo_identical(self):
        self.assertEqual(self.audio.shape[1], 2)
        self.assertTrue(np.array_equal(self.audio[:, 0], self.audio[:, 1]))
        self.assertEqual(self.audio.dtype, np.float32)
        self.assertLessEqual(float(np.max(np.abs(self.audio))), 1.0)

    def test_manifest_contiguous(self):
        segs = self.manifest["segments"]
        pos = 0
        for s in segs:
            self.assertEqual(int(round(s["start"] * SR)), pos, s["id"])
            pos += int(round(s["duration"] * SR))
        self.assertEqual(pos, self.audio.shape[0])
        self.assertEqual(self.manifest["kind"], "complens_dynamics_probe")
        self.assertEqual(self.manifest["version"], 1)
        for s in segs:
            for key in ("kind", "start", "duration", "level_db"):
                self.assertIn(key, s)
            if s["kind"] in ("burst", "ref_burst", "tail", "rest"):
                for key in ("cell", "depth_db", "nominal_depth_db"):
                    self.assertIn(key, s)

    def test_durations_as_configured(self):
        cfg = self.cfg
        for s in self.manifest["segments"]:
            if s["kind"] == "burst" and s["group"] == "matrix":
                self.assertIn(round(s["duration"], 6), cfg.durations)
            if s["kind"] == "ref_burst":
                self.assertAlmostEqual(s["duration"], cfg.ref_burst_s, places=6)
            if s["kind"] == "tail" and s["group"] == "matrix":
                self.assertAlmostEqual(s["duration"], cfg.tail_s, places=6)
            if s["kind"] == "initial_rest":
                self.assertAlmostEqual(s["duration"], cfg.initial_rest_s, places=6)
        cells = {s["cell"] for s in self.manifest["segments"] if s["kind"] == "burst"
                 and s["group"] == "matrix"}
        self.assertEqual(len(cells), len(cfg.depths) * len(cfg.durations))

    def test_levels_hit_targets(self):
        x = self.audio[:, 0].astype(np.float64)
        checked = 0
        for s in self.manifest["segments"]:
            if s["level_db"] is None or s["kind"] in ("sync_noise", "reference_tone",
                                                        "transient_bed", "random_seq"):
                continue
            a = int(round(s["start"] * SR)) + int(0.002 * SR)
            b = int(round((s["start"] + s["duration"]) * SR))
            if b - a < 240:
                continue
            f = s["carrier_hz"]
            period = SR / f
            n = int(period * int((b - a) / period))  # whole carrier periods
            seg = x[a:a + n]
            rms_db = 20 * np.log10(np.sqrt(np.mean(seg ** 2)))
            self.assertAlmostEqual(rms_db, s["level_db"], delta=0.1, msg=s["id"])
            checked += 1
        self.assertGreater(checked, 20)

    def test_no_discontinuities(self):
        x = self.audio[:, 0].astype(np.float64)
        d = np.abs(np.diff(x))
        prev_f = None
        for s in self.manifest["segments"]:
            f = s.get("carrier_hz")
            fmax = max(f or 0.0, prev_f or 0.0)
            prev_f = f if f else prev_f
            if s["kind"] in ("sync_noise", "reference_tone", "gap", "lead_in"):
                continue
            a = int(round(s["start"] * SR))
            lo, hi = max(a - 40, 0), min(a + 40, x.size - 1)
            local_peak = float(np.max(np.abs(x[lo:hi + 1])))
            # A click would be ~ the local peak at 1 kHz; a smooth join moves at most
            # 2 pi f / sr * peak per sample (the sine slope) plus the ramp slope.
            bound = (2.0 * np.pi * fmax / SR + 0.12) * local_peak * 1.05 + 1e-5
            self.assertLess(float(np.max(d[lo:hi])), bound, s["id"])

    def test_matrix_order_not_monotonic(self):
        cells = [(s["nominal_depth_db"], s["duration"]) for s in self.manifest["segments"]
                 if s["kind"] == "burst" and s["group"] == "matrix"]
        for k in (0, 1):
            seq = [c[k] for c in cells]
            self.assertNotEqual(seq, sorted(seq))
            self.assertNotEqual(seq, sorted(seq, reverse=True))

    def test_manifest_without_model(self):
        self.assertIsNone(self.manifest["model"])
        self.assertTrue(any("no --model" in w for w in self.manifest["warnings"]))
        for s in self.manifest["segments"]:
            if s["kind"] == "burst":
                self.assertIsNone(s["depth_db"])
                self.assertIsNotNone(s["level_db"])

    def test_full_and_reduced_build(self):
        # the release ladder (4 x 24 s) is included: 1310 -> 1406 s full, 641 -> 737 s reduced
        for cfg, lo, hi in ((DynamicsConfig.full(), 1385.0, 1425.0),
                            (DynamicsConfig.reduced_preset(), 725.0, 745.0)):
            _, m = DynamicsProbeBuilder(cfg).build()
            self.assertGreater(m["duration"], lo)
            self.assertLess(m["duration"], hi)


class PlannerTests(unittest.TestCase):
    def test_levels_give_target_depth(self):
        for det in ("peak", "rms"):
            pl = LevelPlanner(base_params(detector=det), SR)
            for depth in (3.0, 6.0, 12.0):
                _, ach = pl.level_for_depth(depth)
                self.assertAlmostEqual(ach, depth, delta=0.05)
        # unreachable depth (needs > -3 dBFS): clamped, achieved < target
        lvl, ach = LevelPlanner(base_params(), SR).level_for_depth(18.0)
        self.assertEqual(lvl, -3.0)
        self.assertLess(ach, 18.0)
        # peak detector sees RMS + 3 dB: same GR needs a level ~3 dB lower than RMS.
        lp, _ = LevelPlanner(base_params(detector="peak"), SR).level_for_depth(12.0)
        lr, _ = LevelPlanner(base_params(detector="rms"), SR).level_for_depth(12.0)
        self.assertAlmostEqual(lr - lp, 3.0, delta=0.6)

    def test_pilot_gr_enforced_margin_is_advice(self):
        # direct test: the model must show < 0.01 dB GR at the pilot level
        with self.assertRaises(ValueError):
            build_dynamics_probe(short_config(pilot_db=-22.0), base_params())
        _, m = build_dynamics_probe(short_config(), base_params())
        self.assertFalse(any("pilot is only" in w for w in m["warnings"]))
        # -30 dBFS: no GR (knee starts 3 dB lower), margin < 15 dB -> warning, not an error
        _, m = build_dynamics_probe(short_config(pilot_db=-30.0), base_params())
        self.assertTrue(any("pilot is only" in w for w in m["warnings"]))
        self.assertLess(LevelPlanner(base_params(), SR).gr_at(-30.0), 0.01)

    def test_stereo_link_sum_offsets_level(self):
        mono = LevelPlanner(base_params(stereo_link="sum"), SR, channels=1)
        two = LevelPlanner(base_params(stereo_link="sum"), SR, channels=2)
        l1, a1 = mono.level_for_depth(12.0)
        l2, a2 = two.level_for_depth(12.0)
        self.assertAlmostEqual(l1 - l2, 6.02, delta=0.05)
        self.assertAlmostEqual(a2, 12.0, delta=0.05)
        for link in ("max", "mean", "independent"):
            l3, _ = LevelPlanner(base_params(stereo_link=link), SR, channels=2).level_for_depth(12.0)
            self.assertAlmostEqual(l3, l1, delta=0.01, msg=link)
        # the planner's prediction agrees with the model on an identical-L/R signal
        params = base_params(stereo_link="sum")
        t = np.arange(SR) / SR
        x = np.sin(2 * np.pi * 1000.0 * t) * 10 ** (l2 / 20) * np.sqrt(2)
        comp = UniversalCompressor(params, SR, 2)
        _, gr = comp.process(np.stack([x, x], axis=1), record_gr=True)
        self.assertAlmostEqual(float(np.mean(gr[SR // 2:, 0])), 12.0, delta=0.6)
        # pilot check sees the shifted level: -30 dBFS is fine for max, GR > 0.01 for sum x2
        build_dynamics_probe(short_config(pilot_db=-33.0, channels=2), base_params())
        with self.assertRaises(ValueError):
            build_dynamics_probe(short_config(pilot_db=-33.0, channels=2),
                                 base_params(stereo_link="sum"))

    def test_model_probe_records_depth(self):
        _, m = build_dynamics_probe(short_config(), base_params())
        bursts = [s for s in m["segments"] if s["kind"] == "burst" and s["group"] == "matrix"]
        for s in bursts:
            self.assertEqual(s["depth_db"], s["nominal_depth_db"])
            self.assertAlmostEqual(s["depth_achieved_db"], s["depth_db"], delta=0.05)
        self.assertEqual(m["model"]["threshold_db"], -24.0)


class AnalysisUnitTests(unittest.TestCase):
    def test_lockin_window(self):
        self.assertEqual(lockin_window(1000.0, SR), 96)
        self.assertEqual(lockin_window(5000.0, SR), 96)
        self.assertEqual(lockin_window(100.0, SR), 960)

    def test_nnls_recovers_sparse(self):
        t = np.geomspace(0.005, 20, 120)
        taus = np.geomspace(0.005, 30, 24)
        A = np.exp(-t[:, None] / taus[None, :])
        x_true = np.zeros(24)
        x_true[5], x_true[14] = 2.0, 1.0
        x = nnls(A, A @ x_true)
        self.assertLess(float(np.max(np.abs(A @ x - A @ x_true))), 1e-6)
        self.assertTrue(np.all(x >= 0))

    def test_recovery_times(self):
        t = np.arange(48000) / SR
        gr = 6.0 * np.exp(-t / 0.1)
        r = recovery_times(gr, SR, 6.0)
        self.assertAlmostEqual(r["t50_ms"], 100 * np.log(2), delta=0.1)
        self.assertAlmostEqual(r["t90_ms"], 100 * np.log(10), delta=0.1)
        self.assertIsNone(recovery_times(gr[:100], SR, 6.0)["t50_ms"])
        self.assertIsNone(recovery_times(gr, SR, 0.05)["t50_ms"])


class ExtractionTests(unittest.TestCase):
    """Shortened probe through the reference model (two of the four release modes)."""

    def _run(self, name, tmp, **over):
        params = base_params(**{**MODELS[name], **over})
        # 20 s initial rest: the level reference tone leaves slow-release GR that must
        # decay before the rested gain g0 is measured.
        return run_model(params, short_config(initial_rest_s=20.0, rest_s=6.0), Path(tmp)) + (params,)

    def test_single_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio, manifest, result, gr, params = self._run("single_100ms", tmp)
            self.assertEqual(result["alignment"]["delay_used_samples"], 0)
            self.assertEqual(result["alignment"]["polarity"], 1)
            cmp = compare_extraction(result, manifest, gr)
            self.assertLessEqual(cmp["rmse_db"], 0.1, cmp)
            self.assertLessEqual(cmp["max_abs_db"], 0.5, cmp)
            n_checked = 0
            for c in result["cells"]:
                if c.get("t50_ms") is None or "principal" not in c:
                    continue
                mt, _ = model_t50(c, manifest, gr)
                if mt["t50_ms"] is None:
                    continue
                self.assertLessEqual(abs(c["t50_ms"] - mt["t50_ms"]) / mt["t50_ms"], 0.05, c["cell"])
                n_checked += 1
            self.assertGreater(n_checked, 8)
            # attack t90 of the long bursts vs the model's recorded GR (log-spaced points after
            # the burst start keep the attack in the stored envelope even for 1 s bursts)
            n_att = 0
            for c in result["cells"]:
                if c["group"] != "matrix" or c["burst_duration_s"] < 0.2 or "principal" not in c:
                    continue
                seg = next(x for x in manifest["segments"] if x["id"] == c["principal"])
                a = int(round(seg["start"] * SR))
                body = gr[a:a + int(round(seg["duration"] * SR))]
                mt = attack_times(body, SR)
                self.assertIsNotNone(c["attack_t90_ms"], c["cell"])
                self.assertLessEqual(abs(c["attack_t90_ms"] - mt["attack_t90_ms"])
                                     / mt["attack_t90_ms"], 0.10, c["cell"])
                self.assertIsNotNone(c["attack_t50_ms"])
                self.assertLess(c["attack_t50_ms"], c["attack_t90_ms"])
                # the stored envelope resolves the attack: points within 20 ms of the start
                env = c["envelope"]
                early = [t for t in env["t_s"] if 0.0 <= t <= 0.02]
                self.assertGreaterEqual(len(early), 8, c["cell"])
                n_att += 1
            self.assertGreater(n_att, 3)
            self.assertFalse(result["fingerprints"]["post_burst_overshoot"])
            # single release: t50 independent of duration (ln2 * 100 ms)
            t50s = [c["t50_ms"] for c in result["cells"]
                    if c["group"] == "matrix" and c["t50_ms"] is not None]
            self.assertLess(max(t50s) / min(t50s), 1.1)
            self.assertAlmostEqual(float(np.median(t50s)), 100 * np.log(2), delta=7.0)
            jp, rp = save_dynamics(result, Path(tmp) / "out", Path(tmp) / "dynamics.json")
            self.assertTrue(jp.exists() and rp.exists())
            self.assertIn("Release vs burst duration", rp.read_text(encoding="utf-8"))
            self.assertLessEqual(max(c["envelope"]["n_points"] for c in result["cells"]), 2000)
            json.loads(jp.read_text(encoding="utf-8"))

    def test_dual_duration_dependence_and_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio, manifest, result, gr, params = self._run("dual_50ms_2s", tmp, attack_ms=40.0)
            cmp = compare_extraction(result, manifest, gr)
            self.assertLessEqual(cmp["rmse_db"], 0.1, cmp)
            self.assertLessEqual(cmp["max_abs_db"], 0.5, cmp)
            # The model's slow state charges at the attack rate, so with a 40 ms attack
            # the GR left 1 s after the burst grows over 50 ms -> 1 s, then saturates
            # (with a 5 ms attack it is flat from 50 ms on: the structural limit the
            # duration matrix is designed to expose).
            d12 = [c for c in result["cells"] if c["group"] == "matrix"
                   and c["nominal_depth_db"] == 12.0 and c["gr_1s_after_db"] is not None]
            d12.sort(key=lambda c: c["burst_duration_s"])
            vals = [c["gr_1s_after_db"] for c in d12]
            self.assertGreaterEqual(len(vals), 3)
            self.assertTrue(all(b >= a - 0.02 for a, b in zip(vals, vals[1:])), vals)
            self.assertGreater(vals[-1], vals[0] + 0.3)
            # a 3 s tail after a 2 s slow release is incomplete: flagged, no crash
            self.assertTrue(any(c.get("incomplete_recovery") for c in result["cells"]))
            self.assertTrue(result["fingerprints"]["incomplete_recovery"])


class RestStateTests(unittest.TestCase):
    def test_default_ref_tail_leaves_matrix_cells_at_rest(self):
        """Dual 50 ms / 2 s model: with the default ref tail (= T = 15 s) no main burst starts
        from a charged slow state; the old 5 s ref tail did."""
        cfg = short_config(depths=(12.0,), durations=(0.2, 1.0), mid_depth=12.0, gaps_s=(),
                           trains=(), carrier_cells_hz=(), tail_s=15.0, ref_tail_s=None,
                           initial_rest_s=20.0, rest_s=8.0, step_deep_s=0.3, step_mid_s=0.3,
                           bed_s=1.5, random_s=0.5, end_tail_s=0.5)
        params = base_params(**MODELS["dual_50ms_2s"], attack_ms=40.0)
        with tempfile.TemporaryDirectory() as tmp:
            audio, manifest, result, gr = run_model(params, cfg, Path(tmp))
        for seg in manifest["segments"]:
            if seg["kind"] == "ref_tail" and seg["group"] == "matrix":
                self.assertAlmostEqual(seg["duration"], 15.0, places=6)
            self.assertNotEqual(seg["kind"], "rest")
        matrix = [c for c in result["cells"] if c["group"] == "matrix"]
        self.assertEqual(len(matrix), 2)
        for c in matrix:
            self.assertFalse(c["pre_burst_flag"], (c["cell"], c["pre_gr_db"]))
            self.assertFalse(c["memory_flag"], c["cell"])
        self.assertEqual(result["fingerprints"]["pre_burst_flags"], [])


class PostBurstTests(unittest.TestCase):
    def test_overshoot_flag_and_attack_times(self):
        a = int(0.5 * SR)
        b = a + int(0.1 * SR)
        n = b + SR
        gr = np.zeros(n)
        gr[a:b] = np.linspace(0.0, 4.0, b - a)             # still rising at the burst end
        t = np.arange(n - b) / SR
        gr[b:] = np.where(t < 0.02, 4.0 + 1.0 * t / 0.02, 5.0 * np.exp(-(t - 0.02) / 0.1))
        seg = {"id": "burst_000", "kind": "burst", "start": a / SR, "duration": 0.1}
        row = _burst_stats(gr, 0, SR, seg, {"duration": 1.0})
        self.assertTrue(row["post_overshoot_flag"])
        self.assertGreater(row["post_overshoot_db"], 0.2)
        self.assertAlmostEqual(row["post_overshoot_db"], 5.0 - row["end_gr_db"], delta=0.1)
        # no overshoot when GR is flat at the end and decays
        gr2 = np.zeros(n)
        gr2[a:b] = 4.0
        gr2[b:] = 4.0 * np.exp(-t / 0.1)
        row2 = _burst_stats(gr2, 0, SR, seg, {"duration": 1.0})
        self.assertFalse(row2["post_overshoot_flag"])
        # attack times of a linear ramp to its peak
        r = attack_times(np.linspace(0.0, 4.0, 1000), SR)
        self.assertAlmostEqual(r["attack_t50_ms"], 0.5 * 999 / SR * 1000, delta=0.05)
        self.assertAlmostEqual(r["attack_t90_ms"], 0.9 * 999 / SR * 1000, delta=0.05)
        self.assertIsNone(attack_times(np.full(100, 0.05), SR)["attack_t50_ms"])


class ChannelTests(unittest.TestCase):
    def _render_stereo(self, tmp, params_l, params_r):
        cfg = short_config(depths=(6.0,), durations=(0.2, 1.0), gaps_s=(0.5,), random_s=1.0,
                           bed_s=2.0, carrier_cells_hz=(5000.0,), trains=((2, 0.2, 0.3),),
                           channels=2)
        audio, manifest = build_dynamics_probe(cfg, params_l)
        yl, _ = render(params_l, audio, SR)
        yr, _ = render(params_r, audio, SR)
        tmp = Path(tmp)
        write_wav(tmp / "probe.wav", audio, SR)
        write_wav(tmp / "processed.wav", np.stack([yl, yr], axis=1), SR)
        (tmp / "dynamics.json").write_text(json.dumps(manifest), encoding="utf-8")
        return tmp

    def test_channel_difference_warns_and_channel_option(self):
        left = base_params(**MODELS["single_100ms"])
        right = base_params(**{**MODELS["single_100ms"], "threshold_db": -30.0})
        with tempfile.TemporaryDirectory() as tmp:
            tmp = self._render_stereo(tmp, left, right)
            res = analyze_dynamics(tmp / "probe.wav", tmp / "processed.wav")
            self.assertEqual(res["channel"], 0)
            self.assertTrue(any("--channel 1" in w for w in res["warnings"]), res["warnings"])
            res1 = analyze_dynamics(tmp / "probe.wav", tmp / "processed.wav", channel=1)
            self.assertEqual(res1["channel"], 1)
            self.assertTrue(any("--channel 0" in w for w in res1["warnings"]))
            deep0 = max(c["peak_gr_db"] for c in res["cells"] if c["group"] == "matrix")
            deep1 = max(c["peak_gr_db"] for c in res1["cells"] if c["group"] == "matrix")
            self.assertGreater(deep1, deep0 + 1.0)
            with self.assertRaises(ValueError):
                analyze_dynamics(tmp / "probe.wav", tmp / "processed.wav", channel=2)

    def test_identical_channels_do_not_warn(self):
        p = base_params(**MODELS["single_100ms"])
        with tempfile.TemporaryDirectory() as tmp:
            tmp = self._render_stereo(tmp, p, p)
            res = analyze_dynamics(tmp / "probe.wav", tmp / "processed.wav")
            self.assertFalse(any("--channel" in w for w in res["warnings"]), res["warnings"])


class NoModelTests(unittest.TestCase):
    def test_probe_without_model_analyses(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = short_config(depths=(6.0,), durations=(0.2, 1.0), gaps_s=(0.5,),
                               random_s=1.0, bed_s=2.0, carrier_cells_hz=(5000.0,))
            audio, manifest = build_dynamics_probe(cfg)
            params = base_params(**MODELS["single_100ms"])
            y, _ = render(params, audio, SR)
            tmp = Path(tmp)
            write_wav(tmp / "probe.wav", audio[:, :1], SR)
            write_wav(tmp / "processed.wav", y[:, None], SR)
            (tmp / "dynamics.json").write_text(json.dumps(manifest), encoding="utf-8")
            res = analyze_dynamics(tmp / "probe.wav", tmp / "processed.wav")
            self.assertFalse(res["depth_known"])
            self.assertTrue(res["cells"])
            fp = fingerprints(res["cells"])
            self.assertTrue(fp["duration_table"])
            save_dynamics(res, tmp / "o", tmp / "dynamics.json")


class DegenerateCaptureTests(unittest.TestCase):
    def test_bypass_and_silent_captures_do_not_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cfg = short_config(depths=(6.0,), durations=(0.2,), gaps_s=(0.5,), random_s=1.0,
                               bed_s=2.0, carrier_cells_hz=(5000.0,), trains=((2, 0.2, 0.3),))
            audio, manifest = build_dynamics_probe(cfg)
            write_wav(tmp / "probe.wav", audio[:, :1], SR)
            (tmp / "dynamics.json").write_text(json.dumps(manifest), encoding="utf-8")
            # bypass: GR is zero everywhere, no recovery times, nothing flagged
            write_wav(tmp / "bypass.wav", audio[:, :1], SR)
            res = analyze_dynamics(tmp / "probe.wav", tmp / "bypass.wav")
            for c in res["cells"]:
                self.assertLess(abs(c["peak_gr_db"]), 0.01, c["cell"])
                self.assertIsNone(c["t50_ms"])
                self.assertFalse(c["incomplete_recovery"])
            # silent output: must report, not raise
            write_wav(tmp / "silent.wav", np.zeros((audio.shape[0], 1)), SR)
            res = analyze_dynamics(tmp / "probe.wav", tmp / "silent.wav")
            self.assertTrue(res["warnings"])
            json.dumps(res)


if __name__ == "__main__":
    unittest.main()
