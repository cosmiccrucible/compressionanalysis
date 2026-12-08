"""Dynamics probe: programme-dependent release (memory) measurement signals.

The probe is a second, separate CompLens probe. It leaves signals.ProbeBuilder
untouched and reuses its helpers (sync noise, level reference, segment
manifest). Every burst is a 1 kHz sine (the carrier-check cells use 100 Hz and
5 kHz) sitting on a continuous, phase-continuous pilot tone of the same
carrier, so the compressor gain can be read by lock-in at any time, including
during long recoveries.

Levels are chosen by target gain-reduction depth. With a fitted model the input
level that produces the depth is solved against the model's own static curve
and detector chain (see LevelPlanner). Without a model fixed input levels are
used and the depth is unknown.

Release ladder (``release_ladder``, added with library version 5): the partial-release cells. A
burst at a start depth is followed by a hold at a shallow level that still compresses (the
partial release) and then by the pilot (the full release). They tell a feed-forward from a
feedback detector (a feedback loop approaches a still-compressing level faster, but releases
from below threshold at its raw time constant). Two start depths (deep, mid) x ``ladder_repeats``
cells of ``rest`` + ``ladder_drive_s`` + ``ladder_hold_s`` + ``tail_s``; with the default
``tail_s`` of 15 s the ladder adds 4 x 24 s = 96 s to both the full and the reduced preset
(rests only when the pilot run before it is shorter than ``rest_s``).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .audio import write_wav
from .model import Biquad, BiquadSpec, CompressorParams, target_gr
from .signals import ProbeBuilder, ProbeConfig

KIND = "complens_dynamics_probe"
VERSION = 1

# A sine of RMS level L has peak L + 3.01 dB. The probe never exceeds 0 dBFS
# peak, so sine RMS levels are limited to -3.01 dBFS.
SINE_CREST_DB = 20.0 * math.log10(math.sqrt(2.0))
MAX_LEVEL_DB = -3.0

FULL_DEPTHS = (3.0, 6.0, 12.0, 18.0)
FULL_DURATIONS = (0.05, 0.2, 1.0, 3.0, 10.0, 30.0)
REDUCED_DEPTHS = (6.0, 12.0)
REDUCED_DURATIONS = (0.05, 0.2, 1.0, 3.0, 10.0)

# Fixed input levels (sine RMS dBFS) used without a model. Depths are only an
# ordinal label then; intermediate depths are interpolated.
FIXED_LEVEL_DEPTHS = (3.0, 6.0, 12.0, 18.0)
FIXED_LEVELS_DB = (-30.0, -24.0, -18.0, -12.0)

PILOT_MAX_GR_DB = 0.01          # model GR allowed at the pilot level
PILOT_ADVICE_MARGIN_DB = 15.0   # advised pilot margin below the threshold (warning only)

PILOT_KINDS = {"rest", "initial_rest", "ref_tail", "tail", "pilot_gap", "train_gap"}


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------

@dataclass
class DynamicsConfig:
    sample_rate: int = 48000
    channels: int = 2
    seed: int = 20261102
    reduced: bool = False
    lead_in_s: float = 1.0
    carrier_hz: float = 1000.0
    pilot_db: float = -45.0            # sine RMS dBFS
    ramp_ms: float = 0.5               # raised-cosine level transition
    initial_rest_s: float = 10.0
    rest_s: float = 8.0                # minimum pilot rest before a cell's reference burst
    ref_burst_s: float = 0.05
    ref_tail_s: Optional[float] = None  # pilot tail after the reference burst; None = tail_s
                                        # (the tail doubles as the rest before the main burst)
    tail_s: float = 15.0               # tail T after the main burst
    depths: tuple[float, ...] = FULL_DEPTHS
    durations: tuple[float, ...] = FULL_DURATIONS
    mid_depth: float = 12.0
    deep_depth: float = 18.0
    gaps_s: tuple[float, ...] = (0.5, 2.0, 8.0, 30.0)
    hard_burst_s: float = 10.0
    gap_probe_s: float = 0.2
    trains: tuple[tuple[int, float, float], ...] = ((8, 0.2, 0.3), (8, 0.05, 0.15))
    step_deep_s: float = 3.0
    step_mid_s: float = 5.0
    shallow_depth: float = 3.0         # nominal GR depth of the ladder hold (still compressing)
    ladder_drive_s: float = 3.0        # drive at the start depth
    ladder_hold_s: float = 6.0         # hold at the shallow depth (the partial release)
    ladder_repeats: int = 2
    bed_s: float = 10.0
    peak_ms: float = 5.0
    peak_boost_db: float = 12.0
    peak_period_s: float = 1.0
    carrier_cells_hz: tuple[float, ...] = (100.0, 5000.0)
    carrier_depth: float = 12.0
    carrier_burst_s: float = 1.0
    random_s: float = 60.0
    random_min_s: float = 0.02
    random_max_s: float = 4.0
    end_tail_s: float = 5.0
    model_path: Optional[str] = None

    @classmethod
    def full(cls, **kw: Any) -> "DynamicsConfig":
        return cls(**kw)

    @classmethod
    def reduced_preset(cls, **kw: Any) -> "DynamicsConfig":
        base = dict(reduced=True, depths=REDUCED_DEPTHS, durations=REDUCED_DURATIONS,
                    mid_depth=6.0, deep_depth=12.0, gaps_s=(0.5, 2.0, 8.0),
                    hard_burst_s=5.0, random_s=30.0)
        base.update(kw)
        return cls(**base)


def load_model(path: str | Path) -> CompressorParams:
    """Load CompressorParams from a model.json or an analysis.json."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("kind") == "complens_analysis":
        from .analysis import model_from_analysis
        return model_from_analysis(data)
    if "model" in data:
        return CompressorParams.from_dict(data["model"])
    return CompressorParams.from_dict(data)


# ---------------------------------------------------------------------------
# level planning
# ---------------------------------------------------------------------------

def _biquad_gain_db(spec: BiquadSpec, sr: int, freq: float) -> float:
    b0, b1, b2, a1, a2 = spec.coefficients(sr)
    w = 2.0 * math.pi * freq / sr
    z1 = complex(math.cos(w), -math.sin(w))
    z2 = z1 * z1
    h = (b0 + b1 * z1 + b2 * z2) / (1.0 + a1 * z1 + a2 * z2)
    return 20.0 * math.log10(max(abs(h), 1e-12))


class LevelPlanner:
    """Input level (sine RMS dBFS) that produces a target GR depth.

    Conversion (detector domain): the model's gain computer compares the
    detector output with threshold_db. For a sine of RMS level L the detector
    sees (after input gain and sidechain filters at the carrier)
      - peak detector: the rectified waveform held with detector_release_ms, i.e.
        about L + 3.01 dB (peak = RMS + 3.01 dB), minus a small ripple droop;
      - rms detector: L itself.
    Instead of assuming those constants the planner runs the model's own
    detector recursion on a unit sine at the carrier, keeps the steady-state
    detector waveform (in dB, relative to unit peak), and defines
        GR(L) = mean over the waveform of target_gr(L + 3.01 + det_db_i, p).
    The input level for depth D is the bisection root of GR(L) = D. The static
    curve is assumed to map input level to steady-state GR (closed loop for
    feedback units, as measured by the analyser).

    With stereo_link "sum" the level seen by the gain computer is raised by
    20 log10(channels) dB (+6.02 dB for an identical 2-channel probe).
    """

    def __init__(self, params: CompressorParams, sample_rate: int,
                 carrier_hz: float = 1000.0, channels: int = 1):
        self.p = params
        self.sr = sample_rate
        self.carrier = carrier_hz
        self.channels = max(1, int(channels))
        # stereo_link "sum" adds the detector values of the channels: an identical-L/R
        # probe on N channels is N times (20 log10 N dB) higher in the gain computer.
        # mean (RMS of the values), max and independent leave an identical-L/R level alone.
        self.link_db = (20.0 * math.log10(self.channels)
                        if params.stereo_link == "sum" else 0.0)
        self.det_rel_db = self._detector_waveform()

    def _detector_waveform(self) -> np.ndarray:
        p, sr, f = self.p, self.sr, self.carrier
        warm = max(0.3, 6.0 * p.rms_window_ms * 0.001, 8.0 * p.detector_release_ms * 0.001)
        n = int(round((warm + 4.0 / f) * sr))
        x = np.sin(2.0 * np.pi * f * np.arange(n) / sr) * 10.0 ** (p.input_gain_db / 20.0)
        filters = [Biquad(BiquadSpec(**spec), sr) for spec in p.sidechain_filters]
        rms_alpha = math.exp(-1.0 / max(p.rms_window_ms * 0.001 * sr, 1.0))
        peak_rel = math.exp(-1.0 / max(p.detector_release_ms * 0.001 * sr, 1.0))
        rms_state = 0.0
        det = 0.0
        out = np.empty(n)
        is_rms = p.detector == "rms"
        for i in range(n):
            s = float(x[i])
            for bq in filters:
                s = bq.process(s)
            if is_rms:
                rms_state = rms_alpha * rms_state + (1.0 - rms_alpha) * s * s
                d = math.sqrt(max(rms_state, 0.0))
            else:
                v = abs(s)
                if v >= det:
                    det = v
                else:
                    det = peak_rel * det + (1.0 - peak_rel) * v
                d = det
            out[i] = d
        tail = out[n - int(round(2.0 * sr / f)):]
        step = max(1, tail.size // 64)
        d_db = 20.0 * np.log10(np.maximum(tail[::step], 1e-12))
        return d_db

    def gr_at(self, level_db: float) -> float:
        # det_rel_db is relative to a unit-peak sine; RMS level L has peak L + 3.01.
        det = level_db + SINE_CREST_DB + self.link_db + self.det_rel_db
        return float(np.mean([target_gr(float(v), self.p) for v in det]))

    def level_for_depth(self, depth_db: float) -> tuple[float, float]:
        """Return (level_db, achieved_depth_db); level is clamped at MAX_LEVEL_DB."""
        lo, hi = -90.0, MAX_LEVEL_DB
        if self.gr_at(hi) < depth_db:
            return hi, self.gr_at(hi)
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            if self.gr_at(mid) >= depth_db:
                hi = mid
            else:
                lo = mid
        lvl = round(hi, 3)
        return lvl, self.gr_at(lvl)

    def detector_peak_db(self, level_db: float) -> float:
        return float(level_db + SINE_CREST_DB + self.link_db + np.max(self.det_rel_db))

    def threshold_margin_db(self, level_db: float) -> float:
        """Threshold minus the highest detector level of a sine at level_db."""
        return float(self.p.threshold_db - self.detector_peak_db(level_db))


def _amp(level_db: Optional[float]) -> float:
    if level_db is None:
        return 0.0
    return 10.0 ** (level_db / 20.0) * math.sqrt(2.0)


# ---------------------------------------------------------------------------
# builder
# ---------------------------------------------------------------------------

class DynamicsProbeBuilder(ProbeBuilder):
    def __init__(self, cfg: DynamicsConfig, params: Optional[CompressorParams] = None):
        # The probe is built mono (identical L/R) and expanded once at the end of build().
        super().__init__(ProbeConfig(sample_rate=cfg.sample_rate, channels=1,
                                     seed=cfg.seed, lead_in_s=cfg.lead_in_s))
        self.out_channels = cfg.channels
        self.dc = cfg
        self.params = params
        self.planner = (LevelPlanner(params, cfg.sample_rate, cfg.carrier_hz, cfg.channels)
                        if params else None)
        self.warnings: list[str] = []
        self.levels: dict[float, tuple[float, Optional[float]]] = {}
        self.phase = 0.0
        self.carrier: Optional[float] = None
        self.cur_amp = 0.0
        self.last_sample = 0.0
        self.last_cos = 1.0
        self.pilot_run = 0.0
        self.ramp = max(1, int(round(cfg.ramp_ms * 0.001 * cfg.sample_rate)))
        self.pilot_margin_db: Optional[float] = None
        self._check_pilot()

    # -- levels ---------------------------------------------------------------

    def _check_pilot(self) -> None:
        if self.planner is None:
            self.warnings.append(
                "no --model: input levels are fixed and the GR depth is unknown; "
                "the pilot margin below the threshold could not be verified")
            return
        margin = self.planner.threshold_margin_db(self.dc.pilot_db)
        self.pilot_margin_db = margin
        gr = self.planner.gr_at(self.dc.pilot_db)
        if gr >= PILOT_MAX_GR_DB:
            # Largest pilot level whose GR is below the limit, with 3 dB of slack.
            max_pilot, _ = self.planner.level_for_depth(0.5 * PILOT_MAX_GR_DB)
            raise ValueError(
                f"pilot {self.dc.pilot_db:.1f} dBFS already produces {gr:.3f} dB of gain "
                f"reduction in the model (limit {PILOT_MAX_GR_DB:g} dB; threshold "
                f"{self.params.threshold_db:.1f} dB, detector domain). "
                f"Use --pilot-db {max_pilot - 3.0:.1f} or lower.")
        if margin < PILOT_ADVICE_MARGIN_DB:
            self.warnings.append(
                f"pilot is only {margin:.1f} dB below the model threshold (advice: >= "
                f"{PILOT_ADVICE_MARGIN_DB:g} dB); its GR is {gr:.4f} dB in the model, but a real "
                "unit with a softer knee may compress it")

    def level(self, depth: float) -> tuple[float, Optional[float]]:
        """(input level dBFS RMS, achieved depth dB or None) for a nominal depth."""
        if depth in self.levels:
            return self.levels[depth]
        if self.planner is not None:
            lvl, ach = self.planner.level_for_depth(depth)
            if ach < depth - 0.1:
                self.warnings.append(
                    f"depth {depth:g} dB is not reachable below {MAX_LEVEL_DB:g} dBFS; "
                    f"clamped, achieved {ach:.2f} dB")
            res = (lvl, ach)
        else:
            lvl = float(np.interp(depth, FIXED_LEVEL_DEPTHS, FIXED_LEVELS_DB))
            res = (lvl, None)
        self.levels[depth] = res
        return res

    # -- synthesis --------------------------------------------------------------

    def _synth(self, pieces: list[tuple[int, Optional[float]]], carrier: float) -> np.ndarray:
        sr = self.cfg.sample_rate
        total = sum(n for n, _ in pieces)
        env = np.empty(total, dtype=np.float64)
        pos = 0
        a_prev = self.cur_amp
        for n, lvl in pieces:
            a = _amp(lvl)
            r = min(self.ramp, n)
            w = 0.5 - 0.5 * np.cos(np.pi * (np.arange(r) + 1.0) / r)
            env[pos:pos + r] = a_prev + (a - a_prev) * w
            env[pos + r:pos + n] = a
            a_prev = a
            pos += n
        self.cur_amp = a_prev
        if self.carrier is None or carrier != self.carrier:
            # Carrier change: start the new sine at the value and slope sign of the
            # previous output so the join has no step.
            phase0 = 0.0
            if self.carrier is not None and env[0] > 1e-12:
                phase0 = math.asin(max(-1.0, min(1.0, self.last_sample / env[0])))
                if self.last_cos < 0.0:
                    phase0 = math.pi - phase0
            self.carrier = carrier
            self.phase = phase0
            self.pilot_run = 0.0
        ph = self.phase + 2.0 * np.pi * carrier * np.arange(total, dtype=np.float64) / sr
        x = env * np.sin(ph)
        self.last_sample = float(x[-1])
        self.last_cos = float(math.cos(ph[-1]))
        self.phase = float((self.phase + 2.0 * np.pi * carrier * total / sr) % (2.0 * np.pi))
        return x

    def _emit(self, kind: str, pieces: list[tuple[float, Optional[float]]], *, cell: str,
              group: str, carrier: Optional[float] = None, depth: Optional[float] = None,
              nominal: Optional[float] = None, achieved: Optional[float] = None,
              extra: Optional[dict[str, Any]] = None) -> None:
        sr = self.cfg.sample_rate
        carrier = self.dc.carrier_hz if carrier is None else carrier
        n_pieces = [(max(1, int(round(d * sr))), lvl) for d, lvl in pieces]
        x = self._synth(n_pieces, carrier)
        meta: dict[str, Any] = {
            "group": group, "cell": cell, "carrier_hz": carrier,
            "depth_db": None if depth is None else round(float(depth), 4),
            "nominal_depth_db": nominal,
            "depth_achieved_db": None if achieved is None else round(float(achieved), 4),
        }
        if extra:
            meta.update(extra)
        self._append(x, kind, pieces[-1][1], meta)
        if kind in PILOT_KINDS:
            self.pilot_run += x.shape[0] / sr
        else:
            self.pilot_run = 0.0

    def _pilot(self, kind: str, dur: float, **kw: Any) -> None:
        self._emit(kind, [(dur, self.dc.pilot_db)], **kw)

    def _intended(self, nominal: float) -> tuple[float, Optional[float], Optional[float]]:
        lvl, ach = self.level(nominal)
        depth = nominal if self.planner is not None else None
        return lvl, depth, ach

    def _rest_if_needed(self, carrier: float, **kw: Any) -> None:
        run = self.pilot_run if self.carrier == carrier else 0.0
        need = self.dc.rest_s - run
        if need > 1e-9:
            self._pilot("rest", need, carrier=carrier, **kw)

    # -- segment families ---------------------------------------------------------

    def initial_segments(self) -> None:
        self.silence(self.dc.lead_in_s, "lead_in")
        self.sync()
        self.level_reference()
        self._pilot("initial_rest", self.dc.initial_rest_s, cell="initial", group="initial")

    def _matrix_order(self) -> list[tuple[float, float]]:
        cells = [(d, t) for d in self.dc.depths for t in self.dc.durations]
        if len(cells) < 4:
            return cells
        rng = np.random.default_rng([self.dc.seed, 1])
        dur_rank = np.array([self.dc.durations.index(t) for _, t in cells], dtype=float)
        dep_rank = np.array([self.dc.depths.index(d) for d, _ in cells], dtype=float)
        pos = np.arange(len(cells), dtype=float)

        def corr(a: np.ndarray, b: np.ndarray) -> float:
            if np.std(a) < 1e-12 or np.std(b) < 1e-12:
                return 0.0
            return float(np.corrcoef(a, b)[0, 1])

        best = None
        for _ in range(500):
            perm = rng.permutation(len(cells))
            c1 = abs(corr(pos, dur_rank[perm]))
            c2 = abs(corr(pos, dep_rank[perm]))
            score = max(c1, c2)
            if best is None or score < best[0]:
                best = (score, perm)
            if score < 0.2:
                break
        assert best is not None
        return [cells[i] for i in best[1]]

    def _cell(self, group: str, cid: str, nominal: float, dur: float, carrier: float) -> None:
        lvl, depth, ach = self._intended(nominal)
        tags = dict(cell=cid, group=group, carrier=carrier, depth=depth,
                    nominal=nominal, achieved=ach)
        self._rest_if_needed(carrier, **{k: v for k, v in tags.items() if k != "carrier"})
        self._emit("ref_burst", [(self.dc.ref_burst_s, lvl)], **tags)
        ref_tail = self.dc.tail_s if self.dc.ref_tail_s is None else self.dc.ref_tail_s
        self._pilot("ref_tail", ref_tail, **tags)
        self._emit("burst", [(dur, lvl)], **tags)
        self._pilot("tail", self.dc.tail_s, **tags)

    def matrix(self) -> None:
        for d, t in self._matrix_order():
            self._cell("matrix", f"matrix_d{d:g}_t{int(round(t * 1000))}ms", d, t,
                       self.dc.carrier_hz)

    def gap_test(self) -> None:
        deep_l, deep_d, deep_a = self._intended(self.dc.deep_depth)
        mid_l, mid_d, mid_a = self._intended(self.dc.mid_depth)
        for g in self.dc.gaps_s:
            cid = f"gap_g{int(round(g * 1000))}ms"
            hard = dict(cell=cid, group="gap", depth=deep_d, nominal=self.dc.deep_depth,
                        achieved=deep_a)
            probe = dict(cell=cid, group="gap", depth=mid_d, nominal=self.dc.mid_depth,
                         achieved=mid_a)
            self._rest_if_needed(self.dc.carrier_hz, cell=cid, group="gap")
            self._emit("hard_burst", [(self.dc.hard_burst_s, deep_l)], **hard)
            self._pilot("pilot_gap", g, cell=cid, group="gap", extra={"gap_s": g})
            self._emit("probe_burst", [(self.dc.gap_probe_s, mid_l)], **probe)
            self._pilot("tail", self.dc.tail_s, cell=cid, group="gap")

    def trains(self) -> None:
        mid_l, mid_d, mid_a = self._intended(self.dc.mid_depth)
        for count, dur, gap in self.dc.trains:
            cid = f"train_{int(round(dur * 1000))}ms"
            tags = dict(cell=cid, group="train", depth=mid_d, nominal=self.dc.mid_depth,
                        achieved=mid_a)
            self._rest_if_needed(self.dc.carrier_hz, cell=cid, group="train")
            for i in range(count):
                self._emit("train_burst", [(dur, mid_l)],
                           extra={"index": i, "count": count}, **tags)
                if i < count - 1:
                    self._pilot("train_gap", gap, cell=cid, group="train",
                                extra={"index": i})
            self._pilot("tail", self.dc.tail_s, cell=cid, group="train")

    def steps(self) -> None:
        deep_l, deep_d, deep_a = self._intended(self.dc.deep_depth)
        mid_l, mid_d, mid_a = self._intended(self.dc.mid_depth)
        for cid, (a_l, a_d, a_n, a_s), (b_l, b_d, b_n, b_s) in (
                ("step_down", (deep_l, deep_d, self.dc.deep_depth, self.dc.step_deep_s),
                 (mid_l, mid_d, self.dc.mid_depth, self.dc.step_mid_s)),
                ("step_up", (mid_l, mid_d, self.dc.mid_depth, self.dc.step_deep_s),
                 (deep_l, deep_d, self.dc.deep_depth, self.dc.step_mid_s))):
            self._rest_if_needed(self.dc.carrier_hz, cell=cid, group="step")
            self._emit("step_a", [(a_s, a_l)], cell=cid, group="step", depth=a_d, nominal=a_n)
            self._emit("step_b", [(b_s, b_l)], cell=cid, group="step", depth=b_d, nominal=b_n)
            self._pilot("tail", self.dc.tail_s, cell=cid, group="step")

    def release_ladder(self) -> None:
        """Partial-release cells: drive at a start depth, hold at the shallow depth (partial
        release), then the pilot (full release from the shallow level). Start depths deep and mid
        (a start whose level equals the shallow level is skipped), ``ladder_repeats`` each."""
        sh_l, sh_d, sh_a = self._intended(self.dc.shallow_depth)
        for start in (self.dc.deep_depth, self.dc.mid_depth):
            st_l, st_d, st_a = self._intended(start)
            if abs(st_l - sh_l) < 1e-9:
                continue
            for r in range(max(0, int(self.dc.ladder_repeats))):
                cid = f"ladder_d{start:g}_r{r}"
                self._rest_if_needed(self.dc.carrier_hz, cell=cid, group="ladder")
                self._emit("ladder_a", [(self.dc.ladder_drive_s, st_l)], cell=cid, group="ladder",
                           depth=st_d, nominal=start, achieved=st_a, extra={"repeat": r})
                self._emit("ladder_b", [(self.dc.ladder_hold_s, sh_l)], cell=cid, group="ladder",
                           depth=sh_d, nominal=self.dc.shallow_depth, achieved=sh_a,
                           extra={"repeat": r, "start_depth_db": start})
                self._pilot("tail", self.dc.tail_s, cell=cid, group="ladder")

    def transients(self) -> None:
        mid_l, mid_d, mid_a = self._intended(self.dc.mid_depth)
        peak_l = min(mid_l + self.dc.peak_boost_db, MAX_LEVEL_DB)
        if peak_l < mid_l + self.dc.peak_boost_db - 1e-9:
            self.warnings.append("transient peaks clamped at the 0 dBFS peak limit")
        pk = self.dc.peak_ms * 0.001
        pieces: list[tuple[float, Optional[float]]] = []
        peaks: list[dict[str, float]] = []
        cursor = 0.0
        k = 1
        while k * self.dc.peak_period_s + pk < self.dc.bed_s - 1e-9:
            t = k * self.dc.peak_period_s
            pieces.append((t - cursor, mid_l))
            pieces.append((pk, peak_l))
            peaks.append({"offset_s": round(t, 6), "duration_s": pk, "level_db": peak_l})
            cursor = t + pk
            k += 1
        pieces.append((self.dc.bed_s - cursor, mid_l))
        cid = "transient_bed"
        self._rest_if_needed(self.dc.carrier_hz, cell=cid, group="transient")
        self._emit("transient_bed", pieces, cell=cid, group="transient", depth=mid_d,
                   nominal=self.dc.mid_depth, achieved=mid_a,
                   extra={"bed_level_db": mid_l, "peaks": peaks})
        self._pilot("tail", self.dc.tail_s, cell=cid, group="transient")

    def carrier_cells(self) -> None:
        for f in self.dc.carrier_cells_hz:
            self._cell("carrier", f"carrier_{int(f)}hz", self.dc.carrier_depth,
                       self.dc.carrier_burst_s, f)

    def random_sequence(self) -> None:
        deep_l, deep_d, deep_a = self._intended(self.dc.deep_depth)
        rng = np.random.default_rng([self.dc.seed, 2])
        total = self.dc.random_s
        lo, hi = math.log(self.dc.random_min_s), math.log(self.dc.random_max_s)
        pieces: list[tuple[float, Optional[float]]] = []
        t = 0.0
        sr = self.cfg.sample_rate
        # Piece lengths are rounded to whole samples so the table is exact.
        while t < total - 1e-9:
            d = math.exp(rng.uniform(lo, hi))
            d = round(d * sr) / sr
            d = min(d, total - t)
            lvl = float(round(rng.uniform(self.dc.pilot_db, deep_l), 3))
            pieces.append((d, lvl))
            t += d
        table = []
        t = 0.0
        for d, lvl in pieces:
            table.append({"offset_s": round(t, 6), "duration_s": round(d, 6), "level_db": lvl})
            t += d
        cid = "random"
        self._rest_if_needed(self.dc.carrier_hz, cell=cid, group="random")
        self._emit("random_seq", pieces, cell=cid, group="random", depth=deep_d,
                   nominal=self.dc.deep_depth, achieved=deep_a,
                   extra={"pieces": table})
        self._pilot("tail", self.dc.end_tail_s, cell=cid, group="random")

    # -- assembly -------------------------------------------------------------------

    def build(self) -> tuple[np.ndarray, dict[str, Any]]:
        self.initial_segments()
        self.matrix()
        self.gap_test()
        self.trains()
        self.steps()
        self.release_ladder()
        self.transients()
        self.carrier_cells()
        self.random_sequence()

        mono = np.concatenate(self.parts, axis=0).astype(np.float32)
        self.parts = []
        # One float32 expansion to the output channels (identical L/R).
        audio = np.repeat(mono, self.out_channels, axis=1) if self.out_channels > 1 else mono
        del mono
        sr = self.cfg.sample_rate
        cfg = asdict(self.dc)
        model_info = None
        if self.params is not None:
            model_info = {"path": self.dc.model_path, "name": self.params.name,
                          "threshold_db": self.params.threshold_db,
                          "detector": self.params.detector,
                          "pilot_margin_db": self.pilot_margin_db}
        manifest = {
            "version": VERSION,
            "kind": KIND,
            "sample_rate": sr,
            "channels": self.out_channels,
            "seed": self.dc.seed,
            "duration": round(audio.shape[0] / sr, 6),
            "mode": "reduced" if self.dc.reduced else "full",
            "carrier_hz": self.dc.carrier_hz,
            "pilot_db": self.dc.pilot_db,
            "model": model_info,
            "levels": [{"nominal_depth_db": d, "level_db": v[0], "depth_achieved_db": v[1]}
                       for d, v in sorted(self.levels.items())],
            "warnings": list(self.warnings),
            "segments": self.segments,
            "config": cfg,
        }
        return audio, manifest


def build_dynamics_probe(cfg: Optional[DynamicsConfig] = None,
                         params: Optional[CompressorParams] = None
                         ) -> tuple[np.ndarray, dict[str, Any]]:
    cfg = cfg or DynamicsConfig()
    return DynamicsProbeBuilder(cfg, params).build()


def write_dynamics_probe(out_dir: str | Path, cfg: Optional[DynamicsConfig] = None,
                         params: Optional[CompressorParams] = None,
                         bit_depth: int = 32,
                         markers: bool = False) -> tuple[Path, Path, dict[str, Any]]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = cfg or DynamicsConfig()
    audio, manifest = build_dynamics_probe(cfg, params)
    if markers:
        from .markers import add_markers
        audio, manifest = add_markers(audio, manifest, manifest["sample_rate"])
    wav_path = out / "probe.wav"
    json_path = out / "dynamics.json"
    write_wav(wav_path, audio, manifest["sample_rate"], bit_depth=bit_depth)
    json_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return wav_path, json_path, manifest
