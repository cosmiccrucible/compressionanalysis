"""GPU (torch) batch of the control-rate dynamics simulation ``fit_dynamics.simulate_dynamics``.

``simulate_dynamics`` is a scalar Python loop: one parameter set, one level timeline. The closed-loop
refinement of a feedback fit (``opto_fit.closed_loop_refine``) calls it for every snippet of every
candidate, about 0.6-0.9 s per candidate on a dynamics take, so within its time budget it gets through
only a handful of the evaluations it asks for. Here the same recursion runs for ``P`` parameter sets
times ``S`` level timelines at once (tensors ``[P, S]``, one step per control tick for every lane),
on CUDA in float32 when it is available, otherwise on the CPU in float64 (``opto_torch.resolve_device``
/ ``default_dtype``). On CUDA the per-step body is captured in a CUDA graph of ``_B`` steps; a step
costs ~50-100 us (about 30 small kernels) almost independently of the batch size, so a round of
hundreds of candidates costs about what one numpy evaluation does.

:func:`closed_loop_refine` is the batched counterpart of ``opto_fit.closed_loop_refine`` (selected by its
``device`` argument, which the torch fits of ``opto_torch`` pass): the same snippets, weights and score,
with a shrinking grid search (one batched simulation per round) in place of Nelder-Mead. The weighted
squared error is accumulated inside the step, so no ``[P, S, T]`` trajectory is stored.

Every release mode of ``simulate_dynamics`` is reproduced (single with the linear release term, dual,
auto, opto in the sum and max forms with dose, level / history attack, history on the middle branches,
creep and the linear release of the last branch), feed-forward and feedback, peak and RMS detector,
the parametric knee (hard / quadratic / smooth) and the measured curve with its ratio / knee trim. The
static part (threshold, curve, knee, detector kind, topology, release mode and opto structure) must be
the same for every member of a batch; the time constants and opto weights / coefficients may differ.

Precision (``tests/test_dynamics_torch.py``): float64 on CPU matches ``simulate_dynamics`` to ~1e-9 dB;
float32 on CUDA to ~2e-4 dB on 40 dB swings (the test bound is 2e-3 dB).
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np
import torch

from .model import OPTO_DOSE_REF_DB, CompressorParams, opto_branch_count
from .opto_torch import default_dtype, resolve_device

__all__ = ["resolve_device", "default_dtype", "simulate_batch", "static_key", "BatchSim", "closed_loop_refine"]

_B = 32                                  # steps per CUDA graph replay
_LN10_20 = math.log(10.0) / 20.0
_20_LN10 = 20.0 / math.log(10.0)


# ---------------------------------------------------------------------------
# what a batch shares
# ---------------------------------------------------------------------------

def _mode(p: CompressorParams) -> str:
    m = p.release_mode
    if m == "opto":
        return "opto"
    if m == "auto" and p.release_fast_ms > 0 and p.release_slow_ms > 0:
        return "auto"
    if m == "dual" and p.release_fast_ms > 0 and p.release_slow_ms > 0:
        return "dual"
    return "single"


def static_key(p: CompressorParams) -> tuple:
    """The fields that must be equal across a batch (they select the code path or the static curve)."""
    mode = _mode(p)
    opto = ()
    if mode == "opto":
        k = opto_branch_count(p)
        ext = p.opto_level_k > 0.0 or p.opto_hist_k > 0.0 or p.opto_hist_mid or p.opto_creep > 0.0
        opto = (k, p.opto_combine == "max", p.opto_dose_k > 0.0, bool(ext), p.opto_level_k > 0.0,
                p.opto_hist_k > 0.0, bool(p.opto_hist_mid), p.opto_creep > 0.0, p.opto_lin_db_s > 0.0)
    curve = tuple(tuple(float(v) for v in pt) for pt in (p.curve or []))
    return (mode, p.detector == "rms", p.topology == "feedback" or p.sidechain_source == "output",
            float(p.threshold_db), float(p.ratio), float(p.knee_db), str(p.knee_shape), curve,
            float(p.ratio_ref), float(p.knee_ref), opto)


def _coef(ms: float, dt: float, floor: float) -> float:
    return math.exp(-dt / max(float(ms) * 0.001, floor))


# ---------------------------------------------------------------------------
# the static curve (``model.target_gr``) on tensors
# ---------------------------------------------------------------------------

class _Target:
    """``model.target_gr`` of a level tensor (dB) for one static parameter set."""

    def __init__(self, p: CompressorParams, device: torch.device, dtype: torch.dtype):
        self.thr = float(p.threshold_db)
        ratio, knee, shape = float(p.ratio), float(p.knee_db), str(p.knee_shape)
        self.curve = bool(p.curve)
        self.knee = self._knee(ratio, knee, shape)
        if not self.curve:
            return
        xs = np.asarray([q[0] for q in p.curve], dtype=np.float64)
        ys = np.asarray([q[1] for q in p.curve], dtype=np.float64)
        ref_ratio = p.ratio_ref if p.ratio_ref > 1.001 else p.ratio
        ref_denom = max(1.0 - 1.0 / max(ref_ratio, 1.001), 1e-6)
        self.scale = (1.0 - 1.0 / max(p.ratio, 1.001)) / ref_denom
        ref_knee = p.knee_ref if p.knee_ref > 0.01 else p.knee_db
        self.w = 0.0 if abs(p.knee_db - ref_knee) < 0.01 else \
            float(np.clip(abs(p.knee_db - ref_knee) / max(ref_knee, 4.0), 0.0, 1.0))
        # np.interp(x, xs, ys, left=0, right=ys[-1]) as segment index + slope / intercept tables
        # (segment 0: left of xs[0] -> 0; segment len(xs): right of xs[-1] -> ys[-1])
        n = xs.size
        slope = np.zeros(n + 1)
        icpt = np.zeros(n + 1)
        if n >= 2:
            dx = np.diff(xs)
            sl = np.where(dx > 0, np.diff(ys) / np.where(dx > 0, dx, 1.0), 0.0)
            slope[1:n] = sl
            icpt[1:n] = ys[:-1] - sl * xs[:-1]
        icpt[n] = ys[-1]
        self.xs = torch.tensor(xs, device=device, dtype=dtype)
        self.x0 = torch.tensor(xs[:-1] if n >= 2 else xs[:0], device=device, dtype=dtype)
        self.slope = torch.tensor(slope, device=device, dtype=dtype)
        self.icpt = torch.tensor(icpt, device=device, dtype=dtype)
        self.ys_last = float(ys[-1])
        self.xs_last = float(xs[-1])

    @staticmethod
    def _knee(ratio: float, knee: float, shape: str):
        if ratio <= 1.0:
            return lambda over: torch.zeros_like(over)
        slope = 1.0 - 1.0 / ratio
        if knee <= 0.0 or shape == "hard":
            return lambda over: over.clamp_min(0.0) * slope
        half = knee * 0.5
        if shape == "smooth":
            k = 4.0 / max(knee, 0.01)
            return lambda over: torch.nn.functional.softplus((over * k).clamp(-60.0, 60.0)) * (slope / k)
        c = slope / (2.0 * max(knee, 1e-12))

        def quad(over):
            q = (over + half).clamp_min(0.0)
            return torch.where(over >= half, over * slope, q * q * c)
        return quad

    def __call__(self, level: torch.Tensor) -> torch.Tensor:
        over = level - self.thr
        if not self.curve:
            return self.knee(over)
        # np.interp: exact at the knots; x < xs[0] -> 0 (left), x > xs[-1] -> ys[-1] (right)
        idx = torch.searchsorted(self.xs, over, right=True)
        cp = torch.addcmul(self.icpt[idx], self.slope[idx], over)
        cp = torch.where(over == self.xs_last, torch.full_like(over, self.ys_last), cp) * self.scale
        if self.w == 0.0:
            return cp.clamp_min(0.0)
        return (cp * (1.0 - self.w) + self.knee(over) * self.w).clamp_min(0.0)


# ---------------------------------------------------------------------------
# per-member coefficients
# ---------------------------------------------------------------------------

def _member_coeffs(p: CompressorParams, rate: float) -> dict[str, Any]:
    """The per-member constants of ``simulate_dynamics`` (same expressions, float64)."""
    dt = 1.0 / max(rate, 1.0)
    c: dict[str, Any] = {
        "a": math.exp(-dt / max(float(p.attack_ms) * 0.001, 1e-7)),
        "rel": _coef(p.release_ms, dt, 1e-7),
        "rel_lin": max(0.0, float(p.release_lin_db_s)) * dt,
        "af": _coef(p.release_fast_ms, dt, 1e-7),
        "aslow": _coef(p.release_slow_ms, dt, 1e-7),
        "am": _coef(p.release_memory_ms, dt, 1e-7),
        "rms_alpha": _coef(p.rms_window_ms, dt, 1e-6),
        "peak_rel": _coef(p.detector_release_ms, dt, 1e-6),
        "depth": float(np.clip(p.release_auto_depth, 0.0, 1.0)),
        "curve": max(float(p.release_auto_curve), 0.05),
        "frac": float(np.clip(p.release_fast_fraction, 0.0, 1.0)),
    }
    if p.release_mode == "opto":
        from .model import opto_coeffs, opto_ext
        w, ac, ar, tr0, dose, wref = opto_coeffs(p, rate)
        c.update(ow=w, oac=ac, oar=ar, otr0=tr0, odose=dose, owref=wref,
                 olin=max(0.0, float(p.opto_lin_db_s)) / rate)
        ext = opto_ext(p, rate)
        if ext is not None:
            ta, lvl_k, hist_k, _mid, creep = ext
            c.update(ota=ta, olvl=lvl_k, ohist=hist_k, ocreep=creep,
                     # log1p(-ac[i]) of the middle branches (history on the middle branches)
                     olog=[math.log1p(-a) if a < 1.0 else -math.inf for a in ac])
    return c


class _Members:
    """Per-member constants as ``[P, 1]`` tensors (broadcast against the ``[P, S]`` state)."""

    def __init__(self, ps: Sequence[CompressorParams], rate: float, device: torch.device, dtype: torch.dtype):
        cs = [_member_coeffs(p, rate) for p in ps]

        def col(vals):
            return torch.tensor(vals, device=device, dtype=dtype).reshape(-1, 1)
        for k in cs[0]:
            v0 = cs[0][k]
            if isinstance(v0, list):
                setattr(self, k, [col([c[k][i] for c in cs]) for i in range(len(v0))])
            else:
                setattr(self, k, col([c[k] for c in cs]))


# ---------------------------------------------------------------------------
# the step
# ---------------------------------------------------------------------------

class _State:
    def __init__(self, P: int, S: int, K: int, device: torch.device, dtype: torch.dtype):
        z = lambda: torch.zeros(P, S, device=device, dtype=dtype)   # noqa: E731
        self.det = z()
        self.gr = z()
        self.fast = z()
        self.slow = z()
        self.mem = z()
        self.oy = [z() for _ in range(K)]

    def tensors(self) -> list[torch.Tensor]:
        return [self.det, self.gr, self.fast, self.slow, self.mem, *self.oy]


class BatchSim:
    """The recursion of ``simulate_dynamics`` for ``P`` members x ``S`` timelines."""

    def __init__(self, ps: Sequence[CompressorParams], rate: float, device: torch.device, dtype: torch.dtype):
        if not ps:
            raise ValueError("empty batch")
        key = static_key(ps[0])
        for q in ps[1:]:
            if static_key(q) != key:
                raise ValueError("every member of a batch needs the same static / structural fields "
                                 "(static_key)")
        p = ps[0]
        self.p0 = p
        self.mode = _mode(p)
        self.is_rms = p.detector == "rms"
        self.feedback = p.topology == "feedback" or p.sidechain_source == "output"
        self.device, self.dtype = device, dtype
        self.P = len(ps)
        self.m = _Members(ps, rate, device, dtype)
        self.target = _Target(p, device, dtype)
        if self.mode == "opto":
            self.K = opto_branch_count(p)
            self.omax = p.opto_combine == "max"
            self.odose = p.opto_dose_k > 0.0
            self.oext = hasattr(self.m, "ota")
            self.olvl = self.oext and p.opto_level_k > 0.0
            self.ohist = self.oext and p.opto_hist_k > 0.0
            self.omid = self.oext and bool(p.opto_hist_mid)
            self.ocreep = self.oext and p.opto_creep > 0.0
            self.olin = p.opto_lin_db_s > 0.0
        else:
            self.K = 0

    # one control step for every lane; ``lv`` [S] or [P, S] is the level (dB) incl. the offset
    def step(self, st: _State, lv: torch.Tensor, out: torch.Tensor) -> None:
        m = self.m
        x = lv - st.gr if self.feedback else lv
        lin = torch.exp(x * _LN10_20)
        if self.is_rms:
            st.det.copy_(torch.lerp(lin * lin, st.det, m.rms_alpha))
            det = st.det.clamp_min(0.0).sqrt()
        else:
            det = torch.maximum(lin, torch.lerp(lin, st.det, m.peak_rel))
            st.det.copy_(det)
        # 20 log10(det) for det > 1e-9, else -180 (= 20 log10(1e-9))
        level = torch.where(det > 1e-9, torch.log(det.clamp_min(1e-30)) * _20_LN10,
                            torch.full_like(det, -180.0))
        tgt = self.target(level)
        if self.mode == "opto":
            g = self._opto(st, tgt)
        elif self.mode == "auto":
            up = tgt > st.gr
            ca = torch.where(up, m.a, m.af)
            cs = torch.where(up, m.a, m.aslow)
            st.fast.copy_(torch.lerp(tgt, st.fast, ca))
            st.slow.copy_(torch.lerp(tgt, st.slow, cs))
            mem = torch.where(st.gr >= st.mem, st.gr, torch.lerp(st.gr, st.mem, m.am))
            st.mem.copy_(mem)
            w = (m.depth * (mem.clamp(0.0, 24.0) / 12.0) ** m.curve).clamp(0.0, 1.0)
            g = torch.lerp(st.fast, st.slow, w)
        elif self.mode == "dual":
            up = tgt > st.gr
            ca = torch.where(up, m.a, m.af)
            cs = torch.where(up, m.a, m.aslow)
            st.fast.copy_(torch.lerp(tgt * m.frac, st.fast, ca))
            st.slow.copy_(torch.lerp(tgt * (1.0 - m.frac), st.slow, cs))
            g = st.fast + st.slow
        else:
            up = tgt > st.gr
            g = torch.lerp(tgt, st.gr, torch.where(up, m.a, m.rel))
            # linear release term (rel_lin = 0 leaves g unchanged: max(g - 0, tgt) = g when g >= tgt)
            g = torch.where(up, g, torch.maximum(g - m.rel_lin, tgt))
        st.gr.copy_(g)
        out.copy_(g)

    def _opto(self, st: _State, tgt: torch.Tensor) -> torch.Tensor:
        m = self.m
        K = self.K
        y = st.oy
        if self.odose:
            ar0 = -torch.expm1(-1.0 / (m.otr0 * (1.0 + m.odose * y[K - 1] / m.owref)))
        else:
            ar0 = m.oar[0]
        hf = None
        if self.ohist:
            hf = 1.0 + m.ohist * (y[K - 1] / m.owref)
        total = None
        for i in range(K):
            t = m.ow[i] * tgt
            if i == K - 1 and self.ocreep:
                t = t * (1.0 + m.ocreep)
            yi = y[i]
            up = t > yi
            if i == 0 and (self.ohist or self.olvl):
                f = hf if hf is not None else torch.ones_like(yi)
                if self.olvl:
                    f = f * (1.0 + m.olvl * (t - yi) / OPTO_DOSE_REF_DB)
                # f == 1 -> ac[0] (the numpy path skips the expm1); same value up to rounding
                a_up = torch.where(f == 1.0, m.oac[0], -torch.expm1(-f / m.ota))
            elif self.omid and 0 < i < K - 1 and hf is not None:
                a_up = torch.where(hf == 1.0, m.oac[i], -torch.expm1(m.olog[i] * hf))
            else:
                a_up = m.oac[i]
            a_dn = ar0 if i == 0 else m.oar[i]
            yn = yi + (t - yi) * torch.where(up, a_up, a_dn)
            if self.olin and i == K - 1:
                yn = torch.where(up, yn, torch.maximum(yn - m.olin, t))
            yi.copy_(yn)
            if total is None:
                total = yn.clone() if not self.omax else yn.clamp_min(0.0)
            else:
                total = torch.maximum(total, yn) if self.omax else total + yn
        return total

    # -----------------------------------------------------------------------
    def run(self, levels: torch.Tensor, gm: Optional[torch.Tensor] = None,
            w: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``levels`` ``[S, T]`` (dB, offset included) -> GR ``[P, S, T]``.

        With ``gm`` / ``w`` (``[S, T]``: measured GR and weights, 0 on padding) nothing is stored: the
        result is ``sum_t w (gr - gm)^2`` per member and timeline, ``[P, S]`` (accumulated in the step)."""
        P = self.P
        S, T = levels.shape[-2], levels.shape[-1]
        score = gm is not None
        lv_t = levels.t().contiguous()
        gm_t = gm.t().contiguous() if score else None
        w_t = w.t().contiguous() if score else None
        acc = torch.zeros(P, S, device=self.device, dtype=self.dtype)
        out = None if score else torch.empty(T, P, S, device=self.device, dtype=self.dtype)
        if T == 0:
            return acc if score else out.permute(1, 2, 0)
        st = _State(P, S, self.K, self.device, self.dtype)
        if self.device.type == "cuda":
            self._run_graph(st, lv_t, gm_t, w_t, out, acc)
        else:
            g = torch.empty(P, S, device=self.device, dtype=self.dtype)
            for t in range(T):
                self.step(st, lv_t[t], out[t] if out is not None else g)
                if score:
                    _accumulate(acc, g, gm_t[t], w_t[t])
        return acc if score else out.permute(1, 2, 0)

    def _run_graph(self, st: _State, lv_t, gm_t, w_t, out, acc) -> None:
        T = lv_t.shape[0]
        P, S = acc.shape
        score = gm_t is not None
        z = lambda *sh: torch.zeros(*sh, device=self.device, dtype=self.dtype)   # noqa: E731
        lvb = z(_B, S)
        gmb = z(_B, S) if score else None
        wb = z(_B, S) if score else None
        ob = z(_B, P, S)

        def body():
            for j in range(_B):
                self.step(st, lvb[j], ob[j])
                if score:
                    _accumulate(acc, ob[j], gmb[j], wb[j])
        saved = [t.clone() for t in st.tensors() + [acc]]
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            body()                                   # warm-up (allocator, kernels)
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            body()
        for t, v in zip(st.tensors() + [acc], saved):    # capture does not run, but the warm-up did
            t.copy_(v)
        for b0 in range(0, T, _B):
            r = min(_B, T - b0)
            lvb[:r].copy_(lv_t[b0:b0 + r])
            if score:
                gmb[:r].copy_(gm_t[b0:b0 + r])
                wb[:r].copy_(w_t[b0:b0 + r])
                if r < _B:                           # the rest of the last block scores nothing
                    wb[r:].zero_()
            graph.replay()
            if out is not None:
                out[b0:b0 + r].copy_(ob[:r])


def _accumulate(acc: torch.Tensor, g: torch.Tensor, gm: torch.Tensor, w: torch.Tensor) -> None:
    e = g - gm
    acc.addcmul_(e * e, w)


# ---------------------------------------------------------------------------
# convenience
# ---------------------------------------------------------------------------

def pad_levels(levels: Sequence[Sequence[float]], fill: float = -180.0) -> tuple[np.ndarray, np.ndarray]:
    """Right-pad level timelines to ``[S, T]``; returns (levels, lengths)."""
    lens = np.array([len(lv) for lv in levels], dtype=np.int64)
    T = int(lens.max()) if lens.size else 0
    a = np.full((len(levels), T), fill, dtype=np.float64)
    for i, lv in enumerate(levels):
        a[i, :len(lv)] = np.asarray(lv, dtype=np.float64)
    return a, lens


@torch.no_grad()
def simulate_batch(levels: Sequence[Sequence[float]] | np.ndarray, ps: Sequence[CompressorParams], rate: float,
                   level_offset_db: float = 0.0, device: Any = "auto",
                   dtype: Optional[torch.dtype] = None) -> np.ndarray:
    """``simulate_dynamics`` for every member of ``ps`` on every timeline of ``levels``.

    ``levels``: a list of ``S`` level timelines (dB; any lengths, right-padded internally) or an
    ``[S, T]`` array. Returns float64 ``[P, S, T]`` (entries past a timeline's length are padding)."""
    dev = resolve_device(device)
    dt = dtype or default_dtype(dev)
    if isinstance(levels, np.ndarray) and levels.ndim == 2:
        a = levels.astype(np.float64)
    else:
        a, _ = pad_levels(levels)
    lv = torch.tensor(a + float(level_offset_db), device=dev, dtype=dt)
    sim = BatchSim(list(ps), rate, dev, dt)
    return sim.run(lv).double().cpu().numpy()


# ---------------------------------------------------------------------------
# the closed-loop refinement of a feedback fit, batched (``opto_fit.closed_loop_refine``)
# ---------------------------------------------------------------------------

REFINE_GRID = 4                 # grid points each side of the centre per group (9 per axis)
REFINE_H0 = 0.4                 # first grid spacing (log scale factor); the grid spans +-1.6
REFINE_SHRINK = 1.0 / 3.0       # spacing factor when the best point is inside the grid
REFINE_H_MIN = 5e-4                # converged below this spacing (0.05 % of a time constant)
REFINE_MAX_ROUNDS = 40
REFINE_MAX_LANES = 1 << 17      # members x snippets per batch (the grid is split above it)


def _grid(G: int, n: int) -> np.ndarray:
    ax = np.arange(-n, n + 1, dtype=np.float64)
    return np.stack(np.meshgrid(*([ax] * G), indexing="ij"), axis=-1).reshape(-1, G)


def closed_loop_refine(v: Any, x: np.ndarray, tr: Any, static: CompressorParams, off: float, seconds: float,
                       log=lambda s: None, min_evals: Optional[int] = None, hard_seconds: Optional[float] = None,
                       device: Any = "auto", dtype: Optional[torch.dtype] = None) -> dict[str, Any]:
    """Batched counterpart of ``opto_fit.closed_loop_refine``: the same snippets, groups, bounds, weights,
    score and result dictionary, with the Nelder-Mead search replaced by a shrinking grid search whose
    every round (``(2 REFINE_GRID + 1) ** groups`` candidates x every snippet) is one batched simulation.

    Search: the grid is centred on the best point so far (the teacher-forced fit first) with spacing
    ``REFINE_H0``; when the best point of a round lies inside the grid the spacing shrinks by
    ``REFINE_SHRINK`` (the next grid stays inside the current one), on its edge the grid only moves.
    It stops when the spacing is below ``REFINE_H_MIN`` (converged), or at the time limits of the numpy
    path: a round starts only while ``seconds`` (soft, unless fewer than ``min_evals`` candidates are
    scored) and ``hard_seconds`` (default 4 x ``seconds``) leave room for it. ``evals`` counts candidates.
    The result is kept only when it beats the teacher-forced fit on the same (batched) score."""
    import time
    from . import opto_fit as of
    t_start = time.time()
    min_evals = of.REFINE_MIN_EVALS if min_evals is None else int(min_evals)
    snips = of.refine_snippets(tr)
    steps = sum(b - a for a, b in snips)
    groups: list[list[int]] = []
    for pref in of._REFINE_GROUPS:
        idx = [i for i, n in enumerate(v.names)
               if any(n == q or (q.startswith("tau_") and n.startswith(q)) for q in pref)]
        if idx:
            groups.append(idx)
    out: dict[str, Any] = {"x": np.asarray(x, dtype=np.float64).copy(), "applied": False, "before": None,
                           "after": None, "evals": 0, "seconds": 0.0, "snippet_steps": int(steps),
                           "snippets": len(snips), "groups": len(groups)}
    if not snips or not groups or seconds <= 0.0:
        return out
    ok = np.zeros(tr.n, dtype=bool)
    ok[tr.train_idx] = True
    S = len(snips)
    T = max(b - a for a, b in snips)
    lv = np.full((S, T), -180.0)
    gm = np.zeros((S, T))
    wt = np.zeros((S, T))
    for s, (a, b) in enumerate(snips):
        pre = tr.gr[max(0, a - 25):max(a - 5, 1)] if a > 5 else np.zeros(0)
        pre = pre[np.isfinite(pre)]
        base = float(np.mean(pre)) if pre.size else 0.0
        m = ok[a:b] & np.isfinite(tr.gr[a:b])
        lv[s, :b - a] = tr.level_db[a:b]
        gm[s, :b - a] = np.nan_to_num(tr.gr[a:b] - base, nan=0.0)
        wt[s, :b - a] = np.where(m, 1.0 / (tr.since_s[a:b] + of.WEIGHT_T0_S), 0.0)
    wsum = float(wt.sum())
    if wsum <= 0.0:
        return out
    dev = resolve_device(device)
    dt = dtype or default_dtype(dev)
    lv_t = torch.tensor(lv + float(off), device=dev, dtype=dt)
    gm_t = torch.tensor(gm, device=dev, dtype=dt)
    w_t = torch.tensor(wt / wsum, device=dev, dtype=dt)      # normalised: the sum is the mean square
    lo_v, hi_v = np.array(v.lo), np.array(v.hi)
    x0 = np.asarray(x, dtype=np.float64)
    G = len(groups)
    bound = of.REFINE_BOUND
    soft = t_start + float(seconds)
    hard = t_start + float(hard_seconds if hard_seconds is not None else 4.0 * of.REFINE_HARD_FRACTION * seconds)

    def at(z: np.ndarray) -> np.ndarray:
        xn = x0.copy()
        for g, zz in zip(groups, z):
            xn[g] = x0[g] + zz
        return np.minimum(np.maximum(xn, lo_v), hi_v)

    def scores(zs: np.ndarray) -> np.ndarray:
        ps = [of.to_params(v, of.unpack(v, at(z)), static) for z in zs]
        chunk = max(1, REFINE_MAX_LANES // S)
        res = []
        for i in range(0, len(ps), chunk):
            acc = BatchSim(ps[i:i + chunk], of.GRID_HZ, dev, dt).run(lv_t, gm_t, w_t)
            res.append(acc.double().sum(dim=1).clamp_min(0.0).sqrt().cpu().numpy())
        return np.concatenate(res)

    offs = _grid(G, REFINE_GRID)
    centre = np.zeros(G)
    h = REFINE_H0
    evals, rounds, t_round = 0, 0, 0.0
    before = float("nan")
    best = (float("inf"), np.zeros(G))
    converged = False
    while rounds < REFINE_MAX_ROUNDS:
        now = time.time()
        if rounds >= 1 and (now + t_round > hard or (now > soft and evals >= min_evals)):
            break
        zs = np.clip(centre + h * offs, -bound, bound)
        zs = np.unique(np.round(zs, 12), axis=0)
        if rounds == 0 and not np.any(np.all(zs == 0.0, axis=1)):
            zs = np.vstack([np.zeros(G), zs])
        t0 = time.time()
        f = scores(zs)
        t_round = time.time() - t0
        evals += len(zs)
        rounds += 1
        if rounds == 1:
            before = float(f[np.flatnonzero(np.all(zs == 0.0, axis=1))[0]])
            log(f"  closed-loop refinement (batched, {dev.type}): {S} snippets, {steps} steps, "
                f"{len(zs)} candidates in {t_round:.2f} s, soft budget {seconds:.0f} s, at most "
                f"{hard - t_start:.0f} s; teacher-forced fit scores {before:.3f} dB")
        i = int(np.argmin(f))
        if f[i] < best[0]:
            best = (float(f[i]), zs[i].copy())
        k = np.rint((best[1] - centre) / h) if h > 0 else np.zeros(G)
        inside = bool(np.all((np.abs(k) < REFINE_GRID) | (np.abs(best[1]) >= bound - 1e-12)))
        centre = best[1].copy()
        if inside:
            h *= REFINE_SHRINK
        if h < REFINE_H_MIN:
            converged = True
            break
    after, zb = best
    out.update(before=before, after=float(after), evals=int(evals), seconds=time.time() - t_start,
               rounds=rounds, converged=converged, engine=f"torch:{dev}")
    if after < before - 1e-9:
        out.update(x=at(zb), applied=True)
    log(f"  closed-loop refinement: {before:.3f} -> {after:.3f} dB in {evals} evaluations ({rounds} rounds"
        f"{', converged' if converged else ''}), {out['seconds']:.1f} s "
        f"({'kept' if out['applied'] else 'teacher-forced fit kept'})")
    return out
