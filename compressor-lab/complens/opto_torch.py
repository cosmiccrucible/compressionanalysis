"""GPU (torch) simulator and fitter for the opto release model of :mod:`complens.opto_fit`.

The simulator reproduces ``opto_fit.predict_opto_ext`` / ``predict_opto`` for a *population*
of parameter vectors at once (tensors of shape ``[P, ...]``), for the sum form and the max
form (``opto_combine``) and for every variant ``opto_fit`` supports (K = 2 / 3 branches,
dose, level attack, history attack, history on the middle branches, creep, linear release
of the slowest branch). It uses the same closed form per constant-level segment; the only
stepped loop is the level-dependent attack of branch 0 (``_charge0``), which is stepped for
all members at once (the loop stops when every member has converged below ``tol``).

The objectives are those of ``opto_fit.Problem.rmse`` (``rmse`` and ``logtime_t90``, with the
t90 log-ratio term and the optional main-probe terms of the v2 joint fit): a
:class:`TorchProblem` is built *from* an ``opto_fit.Problem`` so that masks, weights, held-out
handling and t90 specs are the very same arrays.

The fitter (:func:`fit_variant`) is a batched global search in log-parameter space (random
Sobol initialisation, then several CMA-ES strategies evaluated together, thousands of
candidates per generation) followed by a gradient polish (L-BFGS through autograd, with a
sigmoid box parametrisation). The result dictionaries of :func:`fit_one`, :func:`fit_joint`
and :func:`fit_joint_job` have the structure of their ``opto_fit`` counterparts, so the
existing report and model writers work unchanged.

Precision: float64 on CPU matches ``opto_fit`` to ~1e-9 dB; float32 on CUDA to ~1e-4 dB
(``tests/test_opto_torch.py``).
"""

from __future__ import annotations

import math
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch

from . import opto_fit as of
from .model import OPTO_DOSE_REF_DB

DT = of.DT
_NOLOG: Callable[[str], None] = lambda s: None


# ---------------------------------------------------------------------------
# devices
# ---------------------------------------------------------------------------

def resolve_device(device: Any = "auto") -> torch.device:
    """``"auto"`` -> CUDA if available else CPU; otherwise a torch device spec."""
    if isinstance(device, torch.device):
        return device
    if device in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def default_dtype(device: torch.device) -> torch.dtype:
    return torch.float32 if device.type == "cuda" else torch.float64


# ---------------------------------------------------------------------------
# parameters of a population
# ---------------------------------------------------------------------------

@dataclass
class BranchParams:
    """Branch constants of ``P`` population members (every tensor ``[P]``)."""
    P: int
    K: int
    w: list[torch.Tensor]
    inv_c: list[torch.Tensor]           # 1 / charge steps
    inv_r: list[torch.Tensor]           # 1 / release steps
    tr0: torch.Tensor                   # release steps of branch 0
    wref: torch.Tensor
    maxc: bool = False
    mid: bool = False
    k_dose: Optional[torch.Tensor] = None
    c_lvl: Optional[torch.Tensor] = None     # k_lvl / OPTO_DOSE_REF_DB
    k_hist: Optional[torch.Tensor] = None
    creep: Optional[torch.Tensor] = None
    kk_lin: Optional[torch.Tensor] = None    # closed-form constant of the linear release term (last branch)
    ta_max: float = 1.0

    @property
    def dose(self) -> bool:
        return self.k_dose is not None

    @property
    def lvl(self) -> bool:
        return self.c_lvl is not None

    @property
    def hist(self) -> bool:
        return self.k_hist is not None

    @property
    def lin(self) -> bool:
        return self.kk_lin is not None


def _steps(ms: torch.Tensor) -> torch.Tensor:
    return ms.clamp_min(1.0)        # opto_fit._tau_steps at 1 kHz


def branch_params(v: of.Variant, x: torch.Tensor) -> BranchParams:
    """``BranchParams`` of an opto / single / combined variant from log parameters ``x`` ``[P, dim]``."""
    d = {n: torch.exp(x[:, i]) for i, n in enumerate(v.names)}
    P = x.shape[0]
    if v.kind == "opto":
        w, tc, tr = _torch_branches(v, d)
        lin = d.get("r_lin_db_s")
    elif v.kind == "single":
        w, tc, tr, lin = [torch.ones_like(d["attack_ms"])], [d["attack_ms"]], [d["release_ms"]], None
    elif v.kind == "combined":
        w, tc, tr = [torch.ones_like(d["attack_ms"])], [d["attack_ms"]], [d["release_ms"]]
        lin = d["release_lin_db_s"]
    else:
        raise ValueError(f"the torch simulator does not support {v.kind!r} (use the numpy engine)")
    K = len(w)
    trs = [_steps(t) for t in tr]
    cs = [_steps(t) for t in tc]
    bp = BranchParams(P=P, K=K, w=w, inv_c=[1.0 / c for c in cs], inv_r=[1.0 / r for r in trs], tr0=trs[0],
                      wref=(w[K - 1] * OPTO_DOSE_REF_DB).clamp_min(1e-6), maxc=v.maxc, mid=v.mid)
    bp.ta_max = float(cs[0].detach().max())
    if "k_dose" in d:
        bp.k_dose = d["k_dose"]
    if "k_lvl" in d:
        bp.c_lvl = d["k_lvl"] / OPTO_DOSE_REF_DB
    if "k_hist" in d:
        bp.k_hist = d["k_hist"]
    if "c_creep" in d:
        bp.creep = d["c_creep"]
    if lin is not None:
        bp.kk_lin = lin * DT / (-torch.expm1(-1.0 / trs[K - 1]))
    return bp


def _torch_branches(v: of.Variant, d: dict[str, torch.Tensor]) -> tuple[list, list, list]:
    """Tensor version of ``opto_fit.opto_branches``."""
    if v.maxc:
        return [d["w1"], d["w2"]], [d["attack_ms"], d["tau_c2_ms"]], [d["tau_r1_ms"], d["tau_r2_ms"]]
    if v.k == 2:
        return ([1.0 - d["w2"], d["w2"]], [d["attack_ms"], d["tau_c2_ms"]], [d["tau_r1_ms"], d["tau_r2_ms"]])
    w3 = d["f3"]
    w2 = (1.0 - w3) * d["f2"]
    return ([1.0 - w2 - w3, w2, w3], [d["attack_ms"], d["tau_c2_ms"], d["tau_c3_ms"]],
            [d["tau_r1_ms"], d["tau_r2_ms"], d["tau_r3_ms"]])


# ---------------------------------------------------------------------------
# segment simulator
# ---------------------------------------------------------------------------

class SimPlan:
    """Segment structure (start, length, static target) of an ``opto_fit.Sim`` on a device."""

    def __init__(self, sim: of.Sim, device: torch.device, dtype: torch.dtype):
        self.n = int(sim.n)
        self.i0 = [int(a) for a in sim.i0]
        self.cnt = [int(c) for c in sim.cnt]
        self.u = [float(x) for x in sim.u]
        self.m = torch.arange(max(self.cnt) + 2, dtype=dtype, device=device)
        self.device, self.dtype = device, dtype

    @property
    def n_seg(self) -> int:
        return len(self.cnt)


# ---------------------------------------------------------------------------
# the stepped level-attack recursion (forward and adjoint), CUDA-graph accelerated
# ---------------------------------------------------------------------------

_B = 64                               # steps per graph replay
_GRAPHS: dict[tuple, Any] = {}


def _fwd_body(o_in, c, g, buf, tmp, hist):
    o = o_in
    for j in range(buf.shape[0]):
        torch.mul(o, c, out=tmp)
        tmp.add_(1.0)
        tmp.mul_(g[j] if hist else g)
        tmp.exp_()
        torch.mul(o, tmp, out=buf[j])
        o = buf[j]


class _FwdGraph:
    """``_B`` steps of o <- o exp(g (1 + c o)) captured as a CUDA graph (static buffers)."""

    def __init__(self, P: int, dtype: torch.dtype, dev: torch.device, hist: bool):
        self.hist = hist
        self.o_in = torch.zeros(P, dtype=dtype, device=dev)
        self.c = torch.zeros(P, dtype=dtype, device=dev)
        self.g = torch.zeros(_B, P, dtype=dtype, device=dev) if hist else torch.zeros(P, dtype=dtype, device=dev)
        self.buf = torch.zeros(_B, P, dtype=dtype, device=dev)
        self.tmp = torch.zeros(P, dtype=dtype, device=dev)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                _fwd_body(self.o_in, self.c, self.g, self.buf, self.tmp, hist)
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            _fwd_body(self.o_in, self.c, self.g, self.buf, self.tmp, hist)


def _rev_body(A, c, cbar, prev, nxt, gt, g, gg, t1, t2, t3, t4):
    for j in range(prev.shape[0] - 1, -1, -1):
        A.add_(gt[j])
        torch.mul(prev[j], c, out=t1)               # c o_j
        torch.mul(t1, g[j], out=t2)                 # g c o_j
        t1.add_(1.0)                                # 1 + c o_j
        torch.mul(g[j], t1, out=t3)
        t3.exp_()                                   # e_j
        torch.mul(A, nxt[j], out=t4)                # A o_{j+1}
        torch.mul(t4, t1, out=gg[j])                # d/dg_j
        torch.mul(g[j], prev[j], out=t1)
        t1.mul_(t4)
        cbar.add_(t1)                               # d/dc
        t2.add_(1.0)
        A.mul_(t3)
        A.mul_(t2)


class _RevGraph:
    def __init__(self, P: int, dtype: torch.dtype, dev: torch.device):
        z = lambda *s: torch.zeros(*s, dtype=dtype, device=dev)   # noqa: E731
        self.A, self.c, self.cbar = z(P), z(P), z(P)
        self.prev, self.nxt, self.gt, self.g, self.gg = z(_B, P), z(_B, P), z(_B, P), z(_B, P), z(_B, P)
        self.t = [z(P) for _ in range(4)]
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            _rev_body(self.A, self.c, self.cbar, self.prev, self.nxt, self.gt, self.g, self.gg, *self.t)
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            _rev_body(self.A, self.c, self.cbar, self.prev, self.nxt, self.gt, self.g, self.gg, *self.t)


def _graph(kind: str, P: int, dtype: torch.dtype, dev: torch.device, hist: bool = False):
    key = (kind, P, dtype, dev, hist)
    gr = _GRAPHS.get(key)
    if gr is None:
        if len(_GRAPHS) > 24:
            _GRAPHS.clear()
        gr = _FwdGraph(P, dtype, dev, hist) if kind == "fwd" else _RevGraph(P, dtype, dev)
        _GRAPHS[key] = gr
    return gr


@torch.no_grad()
def step_forward(o0: torch.Tensor, c: torch.Tensor, g: torch.Tensor, J: int, tol: float) -> torch.Tensor:
    """Overshoot after each step ``[J', P]`` of o <- o exp(g (1 + c o)); ``g`` = -(f / ta) is ``[P]``
    (constant) or ``[J, P]``. Stops (J' < J) once every member is below ``tol`` after a block."""
    P = o0.shape[0]
    hist = g.dim() == 2
    if o0.device.type != "cuda":
        buf = torch.empty(J, P, dtype=o0.dtype, device=o0.device)
        tmp = torch.empty_like(o0)
        o, done = o0, J
        for j in range(J):
            torch.mul(o, c, out=tmp)
            tmp.add_(1.0)
            tmp.mul_(g[j] if hist else g)
            tmp.exp_()
            torch.mul(o, tmp, out=buf[j])
            o = buf[j]
            if (j & 63) == 63 and not bool((o > tol).any()):
                done = j + 1
                break
        return buf[:done]
    gr = _graph("fwd", P, o0.dtype, o0.device, hist)
    gr.o_in.copy_(o0)
    gr.c.copy_(c)
    if not hist:
        gr.g.copy_(g)
    blocks, steps = [], 0
    while steps < J:
        if hist:
            gb = g[steps:steps + _B]
            r = gb.shape[0]
            gr.g[:r].copy_(gb)
            if r < _B:
                gr.g[r:].zero_()
        gr.graph.replay()
        blocks.append(gr.buf.clone())
        steps += _B
        if steps < J:
            if not bool((gr.buf[_B - 1] > tol).any()):
                break
            gr.o_in.copy_(gr.buf[_B - 1])
    return torch.cat(blocks)[:min(J, steps)]


@torch.no_grad()
def step_reverse(o0: torch.Tensor, c: torch.Tensor, g: torch.Tensor, traj: torch.Tensor, gtraj: torch.Tensor
                 ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Adjoint of :func:`step_forward`: gradients wrt ``(o0, c, g)`` given the trajectory and its gradient."""
    Jf, P = traj.shape
    hist = g.dim() == 2
    prev = torch.cat([o0[None], traj[:-1]])
    gfull = g if hist else g[None, :].expand(Jf, P)
    A = torch.zeros(P, dtype=traj.dtype, device=traj.device)
    cbar = torch.zeros_like(A)
    gg_all = torch.zeros(Jf, P, dtype=traj.dtype, device=traj.device)
    dev = traj.device
    if dev.type != "cuda":
        t = [torch.zeros_like(A) for _ in range(4)]
        _rev_body(A, c, cbar, prev, traj, gtraj, gfull, gg_all, *t)
    else:
        gr = _graph("rev", P, traj.dtype, dev)
        gr.A.zero_()
        gr.cbar.zero_()
        gr.c.copy_(c)
        end = Jf
        while end > 0:
            r = min(_B, end)
            a = end - r
            off = _B - r                       # valid rows sit at the end of the block; pads are identities
            if off:
                gr.prev.zero_(), gr.nxt.zero_(), gr.gt.zero_(), gr.g.zero_()
            gr.prev[off:].copy_(prev[a:end])
            gr.nxt[off:].copy_(traj[a:end])
            gr.gt[off:].copy_(gtraj[a:end])
            gr.g[off:].copy_(gfull[a:end])
            gr.graph.replay()
            gg_all[a:end].copy_(gr.gg[off:])
            end = a
        A, cbar = gr.A.clone(), gr.cbar.clone()
    return A, cbar, (gg_all if hist else gg_all.sum(dim=0))


class _StepFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, o0, c, g, J, tol):
        traj = step_forward(o0, c, g, J, tol)
        ctx.save_for_backward(o0, c, g, traj)
        return traj

    @staticmethod
    def backward(ctx, gtraj):
        o0, c, g, traj = ctx.saved_tensors
        go0, gc, gg = step_reverse(o0, c, g, traj, gtraj.contiguous())
        if gg.dim() == 2 and gg.shape[0] < g.shape[0]:
            gg = torch.cat([gg, gg.new_zeros(g.shape[0] - gg.shape[0], gg.shape[1])])
        return go0, gc, gg, None, None


def _step(o0: torch.Tensor, c: torch.Tensor, g: torch.Tensor, J: int, tol: float, grad: bool) -> torch.Tensor:
    return _StepFn.apply(o0, c, g, J, tol) if grad else step_forward(o0, c, g, J, tol)


def _charge_lvl(bp: BranchParams, t: torch.Tensor, y0: torch.Tensor, fh: Optional[torch.Tensor], n: int,
                m1: torch.Tensor, tol: float, grad: bool) -> torch.Tensor:
    """Branch-0 charge ``[P, n]`` with the level-dependent attack (``_charge0`` with c_lvl > 0)."""
    inv = bp.inv_c[0]
    o0 = (t - y0).clamp_min(0.0)
    over = max(float(o0.detach().max()), 1.0)
    J = min(n, int(bp.ta_max * math.log(over / tol)) + 2)
    if J <= 0:
        J = min(n, 1)
    if fh is None:
        g = -inv
    else:
        g = (-(fh[:, :J] * inv[:, None])).t().contiguous()
    ot = _step(o0, bp.c_lvl, g, J, tol, grad)
    done = ot.shape[0]
    o_end = ot[done - 1]
    head = t[:, None] - ot.t()
    if done >= n:
        return head
    if fh is None:
        x = m1[None, :n - done] * inv[:, None]
    else:
        x = torch.cumsum(fh[:, done:], dim=1) * inv[:, None]
    tail = t[:, None] - o_end[:, None] * torch.exp(-x)
    return torch.cat([head, tail], dim=1)


def _segment(bp: BranchParams, ys: list[torch.Tensor], n: int, u: float, m: torch.Tensor, tol: float,
             grad: bool) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """One constant-level segment: GR ``[P, n]`` and the new branch states (mirrors predict_opto_ext)."""
    K = bp.K
    last = K - 1
    m1 = m[1:n + 1]
    m0 = m[:n]
    tk = bp.w[last] * u
    if bp.creep is not None:
        tk = tk * (1.0 + bp.creep)
    yb = None
    fh = cfh = inv_eff_c = None
    if bp.dose or bp.hist:
        yk0 = ys[last]
        chg = tk > yk0
        inv = torch.where(chg, bp.inv_c[last], bp.inv_r[last])
        xb = m0[None, :] * inv[:, None]
        dd = (yk0 - tk)[:, None]
        if bp.lin:
            kk = torch.where(chg, torch.zeros_like(bp.kk_lin), bp.kk_lin)[:, None]
            val = dd * torch.exp(-xb) + kk * torch.expm1(-xb)
            val = torch.where(chg[:, None], val, val.clamp_min(0.0))
        else:
            val = dd * torch.exp(-xb)
        yb = tk[:, None] + val
        if bp.hist:
            fh = 1.0 + (bp.k_hist / bp.wref)[:, None] * yb
            cfh = torch.cumsum(fh, dim=1)
        if bp.dose:
            eff = bp.tr0[:, None] * (1.0 + (bp.k_dose / bp.wref)[:, None] * yb)
            inv_eff_c = torch.cumsum(1.0 / eff, dim=1)
    total = None
    new: list[torch.Tensor] = []
    for i in range(K):
        t = tk if i == last else bp.w[i] * u
        y0 = ys[i]
        chg = t > y0
        lin_i = bp.lin and i == last
        # release exponent
        if i == 0 and bp.dose:
            xr = inv_eff_c
        else:
            xr = None
        if i == 0 and bp.lvl:
            ych = _charge_lvl(bp, t, y0, fh, n, m1, tol, grad)
            if xr is None:
                xr = m1[None, :] * bp.inv_r[0][:, None]
            dd = (y0 - t)[:, None]
            if lin_i:
                kk = bp.kk_lin[:, None]
                val = (dd * torch.exp(-xr) + kk * torch.expm1(-xr)).clamp_min(0.0)
            else:
                val = dd * torch.exp(-xr)
            yi = torch.where(chg[:, None], ych, t[:, None] + val)
        else:
            if i == 0 and bp.hist:
                xc = cfh * bp.inv_c[0][:, None]
            elif bp.mid and bp.hist and 0 < i < last:
                xc = cfh * bp.inv_c[i][:, None]
            else:
                xc = None
            if xc is None and xr is None:
                inv = torch.where(chg, bp.inv_c[i], bp.inv_r[i])
                x = m1[None, :] * inv[:, None]
            else:
                if xc is None:
                    xc = m1[None, :] * bp.inv_c[i][:, None]
                if xr is None:
                    xr = m1[None, :] * bp.inv_r[i][:, None]
                x = torch.where(chg[:, None], xc, xr)
            dd = (y0 - t)[:, None]
            if lin_i:
                kk = torch.where(chg, torch.zeros_like(bp.kk_lin), bp.kk_lin)[:, None]
                val = dd * torch.exp(-x) + kk * torch.expm1(-x)
                val = torch.where(chg[:, None], val, val.clamp_min(0.0))
            else:
                val = dd * torch.exp(-x)
            yi = t[:, None] + val
        new.append(yi[:, n - 1])
        if total is None:
            total = yi
        elif bp.maxc:
            total = torch.maximum(total, yi)
        else:
            total = total + yi
    return total, new


def iter_blocks(plan: SimPlan, bp: BranchParams, tol: float = 1e-12, grad: bool = False):
    """Yield ``(segment index, GR block [P, n])`` for every segment of ``plan``."""
    ys = [torch.zeros(bp.P, dtype=plan.dtype, device=plan.device) for _ in range(bp.K)]
    for s in range(plan.n_seg):
        blk, ys = _segment(bp, ys, plan.cnt[s], plan.u[s], plan.m, tol, grad)
        yield s, blk


def predict_population(sim: of.Sim, v: of.Variant, x: np.ndarray | torch.Tensor, device: Any = "auto",
                       dtype: Optional[torch.dtype] = None, tol: float = 1e-12) -> np.ndarray:
    """GR prediction ``[P, n]`` (numpy) of the log-parameter vectors ``x`` ``[P, dim]`` (or ``[dim]``)."""
    dev = resolve_device(device)
    dt = dtype or default_dtype(dev)
    xt = torch.as_tensor(np.atleast_2d(np.asarray(x, dtype=np.float64)), dtype=dt, device=dev)
    plan = SimPlan(sim, dev, dt)
    bp = branch_params(v, xt)
    out = torch.empty(xt.shape[0], plan.n, dtype=dt, device=dev)
    with torch.no_grad():
        for s, blk in iter_blocks(plan, bp, tol, False):
            a = plan.i0[s]
            out[:, a:a + plan.cnt[s]] = blk
    return out.cpu().numpy()


# ---------------------------------------------------------------------------
# objective
# ---------------------------------------------------------------------------

class _TraceTerm:
    """Weighted-MSE samples and t90 windows of one (trace, sim) pair of an ``opto_fit.Problem``."""

    def __init__(self, sim: of.Sim, gr: np.ndarray, idx: np.ndarray, w: Optional[np.ndarray],
                 specs: list[tuple[int, int, float]], dev: torch.device, dt: torch.dtype):
        self.plan = SimPlan(sim, dev, dt)
        n = self.plan.n
        wm = np.zeros(n)
        wm[idx] = 1.0 if w is None else w
        self.den = float(idx.size if w is None else w.sum())
        g = np.where(np.isfinite(gr), gr, 0.0)
        self.gr, self.wm, self.has_w = [], [], []
        for a, c in zip(self.plan.i0, self.plan.cnt):
            self.gr.append(torch.as_tensor(g[a:a + c], dtype=dt, device=dev))
            seg = wm[a:a + c]
            self.has_w.append(bool(seg.any()))
            self.wm.append(torch.as_tensor(seg, dtype=dt, device=dev))
        self.specs = specs
        # capture windows of the t90 specs: spec -> ("g"|"t", segment, lo, hi)
        self.caps: list[list[tuple[int, str, int, int]]] = [[] for _ in range(self.plan.n_seg)]
        a_arr = np.array(self.plan.i0)
        for si, (e, tn, _) in enumerate(specs):
            for role, lo, hi in (("g", max(0, e - 5), max(1, e - 1)), ("t", e, e + tn)):
                for s in range(self.plan.n_seg):
                    a, c = self.plan.i0[s], self.plan.cnt[s]
                    l2, h2 = max(lo, a), min(hi, a + c)
                    if l2 < h2:
                        self.caps[s].append((si, role, l2 - a, h2 - a))
        self.has_caps = [bool(c) for c in self.caps]
        self.t90m = np.array([s[2] for s in specs])


class _PointTerm:
    """Plateau / burst-end window means of an ``opto_fit.MainData`` (index_select + matmul)."""

    def __init__(self, plan: SimPlan, pa: np.ndarray, pb: np.ndarray, pval: np.ndarray, dev, dt):
        self.nw = int(pa.size)
        self.pval = torch.as_tensor(pval, dtype=dt, device=dev)
        self.seg: list[Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = []
        for a, c in zip(plan.i0, plan.cnt):
            cols: list[int] = []
            ent: list[tuple[int, int, float]] = []
            for wi in range(self.nw):
                lo, hi = max(int(pa[wi]), a), min(int(pb[wi]), a + c)
                if lo < hi:
                    f = 1.0 / float(pb[wi] - pa[wi])
                    for j in range(lo, hi):
                        ent.append((len(cols), wi, f))
                        cols.append(j - a)
            if not cols:
                self.seg.append(None)
                continue
            W = torch.zeros(len(cols), self.nw, dtype=dt, device=dev)
            for r, wi, f in ent:
                W[r, wi] = f
            self.seg.append((torch.as_tensor(cols, dtype=torch.long, device=dev), W, None))


class TorchProblem:
    """``opto_fit.Problem`` on a torch device: ``objective(x)`` for a population of log-parameters.

    Built from a numpy Problem so that every mask, weight, t90 spec and main-probe term is the
    same data; ``tol`` is the convergence threshold of the level-attack stepping (dB).
    """

    def __init__(self, prob: of.Problem, device: Any = "auto", dtype: Optional[torch.dtype] = None,
                 tol: float = of.SEARCH_TOL_DB):
        self.prob = prob
        self.dev = resolve_device(device)
        self.dt = dtype or default_dtype(self.dev)
        self.tol = float(tol)
        self.terms = [_TraceTerm(sim, tr.gr, ix, w, specs, self.dev, self.dt)
                      for tr, sim, ix, w, specs in zip(prob.traces, prob.sims, prob.idx, prob.w, prob.specs)]
        self.mains = []
        for md in prob.mains:
            term = _TraceTerm(md.sim, md.gr, md.idx, md.w, [], self.dev, self.dt)
            pt = _PointTerm(term.plan, md.pa, md.pb, md.pval, self.dev, self.dt) if md.pa.size else None
            self.mains.append((term, pt, md))
        self.cnt = sum(len(s) for s in prob.specs)
        self.max_cells = max([max(t.plan.cnt) for t in self.terms] + [max(m[0].plan.cnt) for m in self.mains] or [1])

    # -- one trace -----------------------------------------------------------
    def _run_term(self, term: _TraceTerm, pt: Optional[_PointTerm], bp: BranchParams, grad: bool,
                  soft_t90: bool, with_points: bool = False):
        P = bp.P
        num = torch.zeros(P, dtype=torch.float64, device=self.dev)
        wins: dict[int, dict[str, list[torch.Tensor]]] = {}
        pw = torch.zeros(P, pt.nw, dtype=self.dt, device=self.dev) if pt is not None else None
        for s, blk in iter_blocks(term.plan, bp, self.tol, grad):
            if term.has_w[s]:
                e = blk - term.gr[s][None, :]
                num = num + ((e * e) @ term.wm[s]).to(torch.float64)
            if term.has_caps[s]:
                for si, role, lo, hi in term.caps[s]:
                    wins.setdefault(si, {"g": [], "t": []})[role].append(blk[:, lo:hi])
            if pt is not None and pt.seg[s] is not None:
                cols, W, _ = pt.seg[s]
                pw = pw + blk.index_select(1, cols) @ W
        ln2 = torch.zeros(P, dtype=torch.float64, device=self.dev)
        for si, (e, tn, t90m) in enumerate(term.specs):
            g_end = torch.cat(wins[si]["g"], dim=1).mean(dim=1)
            tail = torch.cat(wins[si]["t"], dim=1)
            thr = 0.1 * g_end
            hit = tail <= thr[:, None]
            any_hit = hit.any(dim=1)
            first = torch.argmax(hit.to(torch.int8), dim=1)
            if soft_t90:
                # differentiable crossing time: linear interpolation between the samples around the hit
                f1 = (first - 1).clamp_min(0)
                p0 = tail.gather(1, f1[:, None])[:, 0]
                p1 = tail.gather(1, first[:, None])[:, 0]
                den = (p0 - p1)
                frac = torch.where(den.abs() > 1e-12, (p0 - thr) / den.clamp_min(1e-12), torch.zeros_like(den))
                t_soft = (first.to(tail.dtype) - 1.0 + frac.clamp(0.0, 1.0)).clamp_min(1.0)
                t90 = torch.where(any_hit, torch.where(first > 0, t_soft, torch.ones_like(t_soft)),
                                  torch.full_like(t_soft, float(tn)))
            else:
                t90 = torch.where(any_hit, first.to(tail.dtype), torch.full_like(g_end, float(tn))).clamp_min(1.0)
            ln2 = ln2 + torch.log(t90 / t90m).to(torch.float64) ** 2
        return num, ln2, pw

    def mse(self, x: torch.Tensor, v: of.Variant, grad: bool = False, soft_t90: bool = False) -> torch.Tensor:
        """Mean-square objective ``[P]`` (the ``mse`` of ``Problem.rmse`` before the square root)."""
        bp = branch_params(v, x)
        P = x.shape[0]
        num = torch.zeros(P, dtype=torch.float64, device=self.dev)
        den = 0.0
        ln2 = torch.zeros(P, dtype=torch.float64, device=self.dev)
        for term in self.terms:
            nm, l2, _ = self._run_term(term, None, bp, grad, soft_t90)
            num = num + nm
            den += term.den
            ln2 = ln2 + l2
        mse = num / max(den, 1e-12)
        if self.cnt:
            mse = mse + self.prob.t90_mu * ln2 / self.cnt
        for term, pt, md in self.mains:
            nm, _, pw = self._run_term(term, pt, bp, grad, soft_t90)
            mse = mse + self.prob.w_main * nm / md.wsum
            if pt is not None:
                pe = pw - pt.pval[None, :]
                mse = mse + self.prob.w_pt * (pe * pe).mean(dim=1).to(torch.float64)
        return mse

    def objective(self, x: torch.Tensor, v: of.Variant, grad: bool = False, soft_t90: bool = False) -> torch.Tensor:
        return torch.sqrt(self.mse(x, v, grad, soft_t90))

    def objective_np(self, x: np.ndarray, v: of.Variant, chunk: Optional[int] = None) -> np.ndarray:
        """Objective values of log-parameter rows ``x`` ``[N, dim]`` (numpy in / numpy out), chunked."""
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        chunk = chunk or self.pop_chunk()
        out = np.empty(x.shape[0])
        a = 0
        with torch.no_grad():
            while a < x.shape[0]:
                try:
                    xt = torch.as_tensor(x[a:a + chunk], dtype=self.dt, device=self.dev)
                    out[a:a + chunk] = self.objective(xt, v).cpu().numpy()
                except torch.cuda.OutOfMemoryError:
                    if chunk <= 16:
                        raise
                    chunk //= 2                 # retry the same rows with half the population per batch
                    torch.cuda.empty_cache()
                    continue
                a += chunk
        return out

    def pop_chunk(self) -> int:
        """Largest population evaluated in one batch (bounds the ``[P, n_max]`` temporaries)."""
        budget = 6.0e7 if self.dev.type == "cuda" else 1.5e7
        return int(max(16, min(8192, budget / max(self.max_cells, 1))))


def make_problem(traces: list[of.Trace], statics: list, objective: str = "logtime_t90",
                 mains: Optional[list[Any]] = None, w_main: float = of.W_MAIN, w_pt: float = of.W_PT,
                 t90_mu: float = of.T90_MU, use_holdout: bool = False, tol: float = 1e-12) -> of.Problem:
    """``opto_fit.Problem`` with sims of the given static curves (``mains``: list of ``MainData``)."""
    from .model import sine_detector_offset_db
    sims = [of.Sim(t, s, sine_detector_offset_db(s, int(t.manifest["sample_rate"])), tol)
            for t, s in zip(traces, statics)]
    return of.Problem(traces, sims, use_holdout=use_holdout, weighting=objective, mains=mains,
                      w_main=w_main, w_pt=w_pt, t90_mu=t90_mu)


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------

@dataclass
class Budget:
    """Search budget. ``seconds`` is a wall-clock cap for the whole variant fit."""
    seconds: float = 150.0
    pop: int = 0                    # candidates per generation (0 = device default)
    n_init: int = 0                 # random initial candidates (0 = device default)
    n_strategies: int = 6           # parallel CMA-ES strategies
    init_frac: float = 0.10         # share of the time budget spent on the random initialisation
    polish_frac: float = 0.25       # share spent on the gradient polish
    max_gen: int = 400
    n_polish: int = 3
    polish_iters: int = 40
    sigma0: float = 0.15            # initial step (fraction of the box) of random-start strategies
    sigma_seed: float = 0.04        # initial step of strategies started from given seeds
    tol_search: float = of.SEARCH_TOL_DB * 100.0


def _device_defaults(dev: torch.device, b: Budget) -> tuple[int, int]:
    if dev.type == "cuda":
        return (b.pop or 2048), (b.n_init or 8192)
    return (b.pop or 384), (b.n_init or 1536)


class _CMA:
    """(mu/mu_w, lambda)-CMA-ES in the unit box with clipping; one strategy."""

    def __init__(self, mean: np.ndarray, sigma: float, lam: int, rng: np.random.Generator):
        n = mean.size
        self.n, self.lam, self.rng = n, lam, rng
        self.mean = mean.copy()
        self.sigma = float(sigma)
        mu = lam // 2
        w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        self.w = w / w.sum()
        self.mu = mu
        self.mueff = 1.0 / float(np.sum(self.w ** 2))
        me = self.mueff
        self.cc = (4 + me / n) / (n + 4 + 2 * me / n)
        self.cs = (me + 2) / (n + me + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + me)
        self.cmu = min(1 - self.c1, 2 * (me - 2 + 1 / me) / ((n + 2) ** 2 + me))
        self.damps = 1 + 2 * max(0.0, math.sqrt((me - 1) / (n + 1)) - 1) + self.cs
        self.chin = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.pc = np.zeros(n)
        self.ps = np.zeros(n)
        self.C = np.eye(n)
        self.B = np.eye(n)
        self.D = np.ones(n)
        self.gen = 0
        self.best_x: Optional[np.ndarray] = None
        self.best_f = math.inf

    def ask(self) -> np.ndarray:
        z = self.rng.standard_normal((self.lam, self.n))
        y = (z * self.D) @ self.B.T
        self.y = y
        x = self.mean + self.sigma * y
        self.x_raw = x
        return np.clip(x, 0.0, 1.0)

    def tell(self, xc: np.ndarray, f: np.ndarray) -> None:
        order = np.argsort(f)
        if f[order[0]] < self.best_f:
            self.best_f, self.best_x = float(f[order[0]]), xc[order[0]].copy()
        sel = order[:self.mu]
        # steps are taken in the clipped space: y = (x_clipped - mean) / sigma
        ysel = (xc[sel] - self.mean) / self.sigma
        yw = self.w @ ysel
        self.mean = self.mean + self.sigma * yw
        n = self.n
        Cinvsqrt = (self.B / self.D) @ self.B.T
        self.ps = (1 - self.cs) * self.ps + math.sqrt(self.cs * (2 - self.cs) * self.mueff) * (Cinvsqrt @ yw)
        hsig = (np.linalg.norm(self.ps) / math.sqrt(1 - (1 - self.cs) ** (2 * (self.gen + 1))) / self.chin
                < 1.4 + 2 / (n + 1))
        self.pc = (1 - self.cc) * self.pc + (math.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw if hsig else 0.0)
        rank_mu = (ysel.T * self.w) @ ysel
        self.C = ((1 - self.c1 - self.cmu) * self.C
                  + self.c1 * (np.outer(self.pc, self.pc) + (0.0 if hsig else self.cc * (2 - self.cc)) * self.C)
                  + self.cmu * rank_mu)
        self.sigma *= math.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chin - 1))
        self.sigma = float(min(self.sigma, 0.5))
        self.C = (self.C + self.C.T) / 2
        d2, B = np.linalg.eigh(self.C)
        d2 = np.maximum(d2, 1e-20)
        self.D, self.B = np.sqrt(d2), B
        self.gen += 1

    @property
    def spread(self) -> float:
        return self.sigma * float(self.D.max())


def _select_starts(xs: np.ndarray, vals: np.ndarray, m: int, sep: float = 0.08) -> list[np.ndarray]:
    starts: list[np.ndarray] = []
    for i in np.argsort(vals):
        if all(np.max(np.abs(xs[i] - s)) > sep for s in starts):
            starts.append(xs[i])
        if len(starts) >= m:
            break
    return starts


def search(tp: TorchProblem, v: of.Variant, rng: np.random.Generator, budget: Budget,
           extra_starts: Optional[list[np.ndarray]] = None, log: Callable[[str], None] = _NOLOG
           ) -> tuple[np.ndarray, float, int]:
    """Global search (Sobol initialisation + parallel CMA-ES strategies) then gradient polish.

    Returns ``(x_log, objective, evaluations)``; the objective is the torch (search-tolerance) one."""
    t_start = time.time()
    lo, hi = np.array(v.lo), np.array(v.hi)
    dim = lo.size
    span = hi - lo
    dev = tp.dev
    pop, n_init = _device_defaults(dev, budget)
    chunk = tp.pop_chunk()
    evals = 0
    seeds = [np.clip((np.asarray(s, dtype=np.float64) - lo) / span, 0.0, 1.0) for s in (extra_starts or [])]

    def f_unit(z: np.ndarray) -> np.ndarray:
        nonlocal evals
        evals += z.shape[0]
        return tp.objective_np(lo + z * span, v, chunk)

    # -- random initialisation -------------------------------------------------
    t_init = budget.seconds * budget.init_frac
    sob = torch.quasirandom.SobolEngine(dim, scramble=True, seed=int(rng.integers(1, 2 ** 31 - 1)))
    zs, vals = [], []
    n_done = 0
    while n_done < n_init:
        k = min(chunk, n_init - n_done)
        z = sob.draw(k).numpy()
        zs.append(z)
        vals.append(f_unit(z))
        n_done += k
        if time.time() - t_start > t_init and n_done >= chunk:
            break
    for s in seeds:
        zs.append(s[None, :])
        vals.append(f_unit(s[None, :]))
    Z, F = np.concatenate(zs), np.concatenate(vals)
    best_i = int(np.argmin(F))
    best_z, best_f = Z[best_i].copy(), float(F[best_i])
    log(f"    init: {Z.shape[0]} candidates, best {best_f:.4f} ({time.time() - t_start:.1f} s)")

    # -- CMA-ES strategies -----------------------------------------------------
    m_rand = max(budget.n_strategies - len(seeds), 1 if not seeds else 0)
    strategies: list[_CMA] = []
    lam_each = max(pop // max(len(seeds) + m_rand, 1), 16)
    for s in seeds:
        strategies.append(_CMA(s, budget.sigma_seed, lam_each, rng))
    for z0 in _select_starts(Z, F, m_rand):
        strategies.append(_CMA(z0, budget.sigma0, lam_each, rng))
    t_polish = budget.seconds * budget.polish_frac
    t_cma_end = t_start + budget.seconds - t_polish
    stall = 0
    gen = 0
    while gen < budget.max_gen and time.time() < t_cma_end:
        xs = [c.ask() for c in strategies]
        fs = f_unit(np.concatenate(xs))
        a = 0
        prev = best_f
        for c, x in zip(strategies, xs):
            c.tell(x, fs[a:a + x.shape[0]])
            a += x.shape[0]
            if c.best_f < best_f:
                best_f, best_z = c.best_f, c.best_x.copy()
        gen += 1
        if best_f < prev - 1e-7 * max(prev, 1e-3):
            stall = 0
        else:
            stall += 1
        if gen % 10 == 0:
            log(f"    gen {gen}: best {best_f:.5f}, spread {max(c.spread for c in strategies):.2e} "
                f"({time.time() - t_start:.0f} s)")
        if all(c.spread < 1e-5 for c in strategies) or stall >= 60:
            break
    log(f"    CMA: {gen} generations of {sum(c.lam for c in strategies)}, best {best_f:.5f} "
        f"({time.time() - t_start:.0f} s)")

    # -- gradient polish -------------------------------------------------------
    cands = [best_z] + [c.best_x for c in strategies if c.best_x is not None]
    cf = f_unit(np.array(cands))
    order = np.argsort(cf)
    picks = _select_starts(np.array(cands)[order], cf[order], budget.n_polish, sep=0.02)
    t_end = t_start + budget.seconds
    for z0 in picks:
        if time.time() >= t_end:
            break
        z1, f1, ne = polish(tp, v, z0, lo, span, deadline=t_end, iters=budget.polish_iters)
        evals += ne
        if f1 < best_f:
            log(f"    polish {best_f:.5f} -> {f1:.5f}")
            best_f, best_z = f1, z1
    return lo + best_z * span, best_f, evals


def polish(tp: TorchProblem, v: of.Variant, z0: np.ndarray, lo: np.ndarray, span: np.ndarray,
           deadline: float, iters: int = 40) -> tuple[np.ndarray, float, int]:
    """L-BFGS through autograd from the unit-box point ``z0`` (sigmoid box parametrisation).

    The t90 term uses a differentiable (interpolated) crossing time while polishing; the returned
    objective is the exact (integer t90) one, and ``z0`` is returned when nothing improved."""
    dev, dt = tp.dev, tp.dt
    zc = np.clip(z0, 1e-4, 1 - 1e-4)
    s = torch.as_tensor(np.log(zc / (1 - zc)), dtype=dt, device=dev)[None, :].clone().requires_grad_(True)
    lo_t = torch.as_tensor(lo, dtype=dt, device=dev)
    span_t = torch.as_tensor(span, dtype=dt, device=dev)
    opt = torch.optim.LBFGS([s], lr=1.0, max_iter=iters, max_eval=int(iters * 1.5), history_size=20,
                            tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn="strong_wolfe")
    nev = 0

    def closure():
        nonlocal nev
        nev += 1
        opt.zero_grad()
        if time.time() > deadline:
            raise _Deadline()
        x = lo_t + span_t * torch.sigmoid(s)
        loss = tp.mse(x, v, grad=True, soft_t90=True).sum().to(dt)
        loss.backward()
        return loss

    try:
        opt.step(closure)
    except _Deadline:
        pass
    z1 = torch.sigmoid(s.detach()).cpu().numpy()[0].astype(np.float64)
    if not np.all(np.isfinite(z1)):
        z1 = z0
    f0 = float(tp.objective_np(lo + z0[None, :] * span, v)[0])
    f1 = float(tp.objective_np(lo + z1[None, :] * span, v)[0])
    return (z1, f1, nev) if f1 < f0 else (z0, f0, nev)


class _Deadline(Exception):
    pass


# ---------------------------------------------------------------------------
# fitters with the result structures of opto_fit
# ---------------------------------------------------------------------------

def _fit_rng(seed: int, name: str, tag: int) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(name.encode()), tag])


def _budget_for(quick: bool, budget: Optional[Budget], budget_s: Optional[float]) -> Budget:
    b = budget or Budget(seconds=30.0 if quick else 150.0)
    if budget_s is not None:
        b = Budget(**{**b.__dict__, "seconds": float(budget_s)})
    return b


def fit_one(tr: of.Trace, static: Any, objective: str, oi: int, kind: str, k: int, dose: bool, seed: int,
            quick: bool, device: Any = "auto", budget: Optional[Budget] = None, budget_s: Optional[float] = None,
            log: Callable[[str], None] = _NOLOG, refine_budget_s: Optional[float] = None,
            **flags: bool) -> dict[str, Any]:
    """GPU counterpart of ``opto_fit._fit_one``: one variant, one objective, one trace.

    Same result dictionary (``evaluate`` + name / kind / k / dose / objective_value / theta / seconds /
    evals), with the objective recomputed by the numpy ``Problem`` at the tight tolerance."""
    if kind == "dual":
        return of._fit_one(tr, static, objective, oi, kind, k, dose, seed, quick)
    from .model import sine_detector_offset_db
    off = sine_detector_offset_db(static, int(tr.manifest["sample_rate"]))
    sim = of.Sim(tr, static, off)
    prob = of.Problem([tr], [sim], weighting=objective)
    v = of.make_variant(kind, k, dose, **flags)
    b = _budget_for(quick, budget, budget_s)
    dev = resolve_device(device)
    tp = TorchProblem(prob, dev, tol=b.tol_search)
    t0 = time.time()
    x, _, ne = search(tp, v, _fit_rng(seed, v.name, oi), b, log=log)
    refine = None
    if of.is_feedback(static):
        # Revision 10: a teacher-forced feedback fit has time constants that are too short (the constant
        # per-segment target ignores the loop pulling back while it charges); refine them free-running.
        rb = float(refine_budget_s) if refine_budget_s is not None else b.seconds
        refine = of.closed_loop_refine(v, x, tr, static, off, of.REFINE_FRACTION * rb, log=log,
                                       hard_seconds=of.REFINE_HARD_FRACTION * rb, device=dev)
        x = refine["x"]
    f = prob.rmse(v, of.unpack(v, x))
    f_tf = f
    res = of.evaluate(v, x, tr, sim)
    res["bic_plain_mse"] = res["bic"]
    res.update(of.info_criteria(f * f, int(tr.train_idx.size), v.n_params))
    res.update({"name": v.name, "kind": kind, "k": k, "dose": dose, "objective_value": f,
                "theta": x.tolist(), "seconds": time.time() - t0, "evals": ne, "engine": f"torch:{dev}"})
    _use_refine_score(res, refine, f_tf, tr, v)
    return res


def _use_refine_score(res: dict[str, Any], refine: Optional[dict[str, Any]], f_tf: float, tr: of.Trace,
                      v: of.Variant) -> None:
    """Revision 10: a feedback variant's teacher-forced objective says little about its free-running
    quality (and changes with the refinement), so the free-running refinement score replaces
    ``objective_value`` and the BIC that ``recommend`` and the memory gate compare; the teacher-forced
    values stay as ``tf_objective_value`` / ``tf_bic``. Feed-forward fits (``refine`` None) are unchanged."""
    if refine is None:
        return
    res["closed_loop_refine"] = {kk: vv for kk, vv in refine.items() if kk != "x"}
    if refine.get("after") is None:
        return
    res["tf_objective_value"], res["tf_bic"] = f_tf, res.get("bic")
    after = float(refine["after"])
    res["objective_value"] = after
    res.update(of.info_criteria(after * after, int(tr.train_idx.size), v.n_params))
    res["objective_kind"] = "closed_loop_refine"


def fit_session(tr: of.Trace, static: Any, seed: int = 20261128, quick: bool = False,
                log: Callable[[str], None] = _NOLOG, device: Any = "auto", budget_s: Optional[float] = None
                ) -> dict[str, Any]:
    """GPU counterpart of ``opto_fit.fit_session`` (all variants under both objectives)."""
    from .model import sine_detector_offset_db
    off = sine_detector_offset_db(static, int(tr.manifest["sample_rate"]))
    out: dict[str, Any] = {"detector_offset_db": off, "objectives": {o: {} for o in of.OBJECTIVES}}
    for oi, objective in enumerate(of.OBJECTIVES):
        for kind, k, dose in of.MEMORYLESS + of.VARIANTS:
            res = fit_one(tr, static, objective, oi, kind, k, dose, seed, quick, device=device, budget_s=budget_s)
            out["objectives"][objective][res["name"]] = res
            log(f"  [{objective}] {res['name']}: train {res['train_rmse_db']:.3f} dB, hold-out "
                f"{res['holdout_rmse_db']:.3f} dB, t90 |ln| {of._f(res['t90_error']['mean_abs_ln'], 2)}, "
                f"{res['evals']} evals, {res['seconds']:.0f} s")
    return out


def fit_joint(traces: list[of.Trace], statics: list, v: of.Variant, seed: int = 20261128, quick: bool = False,
              objective: str = "logtime_t90", log: Callable[[str], None] = _NOLOG, device: Any = "auto",
              budget_s: Optional[float] = None) -> dict[str, Any]:
    """GPU counterpart of ``opto_fit.fit_joint`` (shared release parameters over several traces)."""
    prob = make_problem(traces, statics, objective)
    b = _budget_for(quick, None, budget_s)
    tp = TorchProblem(prob, device, tol=b.tol_search)
    x, _, ne = search(tp, v, _fit_rng(seed, v.name, 7), b, log=log)
    f = prob.rmse(v, of.unpack(v, x))
    d = of.unpack(v, x)
    per = []
    for t, sim in zip(traces, prob.sims):
        pred = of.predict(v, sim, d)
        per.append({"name": t.name, "train_rmse_db": of._rmse(pred, t, t.train_idx),
                    "holdout_rmse_db": of._rmse(pred, t, t.holdout_idx),
                    "t90_error": of.t90_log_error(pred, t),
                    "group_rmse_db": of.group_rmse(pred, t), "tables": of.cell_tables(pred, t)})
    return {"variant": v.name, "objective": objective, "params": d, "theta": x.tolist(),
            "objective_value": f, "flags": of.bound_flags(v, x), "sessions": per, "evals": ne,
            "engine": f"torch:{tp.dev}"}


def fit_joint_job(session_dir: str, scratch: Optional[str], flags: dict[str, bool], seed: int, quick: bool,
                  starts: list[tuple[dict[str, bool], list[float]]], polish_only: bool = False,
                  t90_mu: float = of.T90_MU, device: Any = "auto", budget_s: Optional[float] = None,
                  ctx: Optional[dict[str, Any]] = None, k: int = 3, log: Callable[[str], None] = _NOLOG
                  ) -> dict[str, Any]:
    """GPU counterpart of ``opto_fit._fit_joint_job`` (dynamics probe + main-probe segments).

    ``starts`` seeds the search as in the numpy job (nested variants, v1); the result dictionary
    is the same. ``ctx`` may carry a preloaded ``opto_fit._joint_context``."""
    ctx = ctx or of._joint_context(session_dir, scratch, of.SEARCH_TOL_DB)
    prob = of.Problem([ctx["tr"]], [ctx["sim"]], weighting="logtime_t90", mains=[ctx["md"]],
                      w_main=of.W_MAIN, w_pt=of.W_PT, t90_mu=t90_mu)
    v = of.make_variant("opto", k, **flags)
    b = _budget_for(quick, None, budget_s)
    if polish_only:
        b = Budget(**{**b.__dict__, "seconds": b.seconds * 0.35, "n_init": 256, "init_frac": 0.05,
                      "n_strategies": 0})
    extra: list[np.ndarray] = []
    for fl, th in starts:
        sv = of.make_variant("opto", k, **fl)
        for frac in (0.0, 0.45):
            extra.append(of._map_theta(sv, np.asarray(th), v, frac))
    tp = TorchProblem(prob, device, tol=b.tol_search)
    t0 = time.time()
    x, _, ne = search(tp, v, _fit_rng(seed, v.name, 2), b, extra_starts=extra, log=log)
    # exact (tight-tolerance) objective for the reported value
    tight = of.Problem([ctx["tr"]], [of.Sim(ctx["tr"], ctx["static"], ctx["off"], 1e-12)], weighting="logtime_t90",
                       mains=[of.MainData(ctx["mt"], 1e-12)], w_main=of.W_MAIN, w_pt=of.W_PT, t90_mu=t90_mu)
    f = tight.rmse(v, of.unpack(v, x))
    return {"name": v.name, "flags": flags, "theta": x.tolist(), "objective_value": f,
            "seconds": time.time() - t0, "evals": ne, "n_params": v.n_params,
            "bound_flags": of.bound_flags(v, x), "engine": f"torch:{tp.dev}"}


# ---------------------------------------------------------------------------
# wizard project adapter
# ---------------------------------------------------------------------------

SUM_VARIANTS = ["opto K=3 +dose", "opto K=2 +dose"]
MAX_VARIANTS = ["opto K=2 max", "opto K=2 max +dose"]
PLAIN_FORMS = [("single", 1, False), ("combined", 1, False)]


def parse_variant(spec: Any) -> tuple[str, int, dict[str, bool]]:
    """``(kind, k, flags)`` of a variant given as a name (``"opto K=3 +dose +lvl"``, ``"opto K=2 max"``),
    a ``Variant`` or a dict (``kind``, ``k``, flags)."""
    if isinstance(spec, of.Variant):
        kind = "opto_max" if spec.maxc else spec.kind
        return kind, spec.k, {f: getattr(spec, f) for f in ("dose", "lvl", "hist", "creep", "mid", "lin")
                              if getattr(spec, f)}
    if isinstance(spec, dict):
        d = dict(spec)
        return d.pop("kind", "opto"), int(d.pop("k", 3)), {k: bool(x) for k, x in d.items() if x}
    toks = str(spec).replace("histmid", "hist mid").replace("+", " ").split()
    k = 3
    kind = "opto"
    flags: dict[str, bool] = {}
    for t in toks:
        if t.startswith("K="):
            k = int(t[2:])
        elif t == "max":
            kind = "opto_max"
        elif t in ("dose", "lvl", "hist", "creep", "mid", "lin"):
            flags[t] = True
        elif t not in ("opto",):
            raise ValueError(f"unknown variant token {t!r} in {spec!r}")
    return kind, k, flags


def _read_json(p: Path) -> Any:
    import json
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _plan_ids_by_index(project: Path) -> dict[int, str]:
    try:
        plan = _read_json(project / "plan.json")
        return {int(t["index"]): str(t["id"]) for t in plan.get("takes", []) if "index" in t and "id" in t}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def resolve_project_take(project: Path, take: str) -> Path:
    """Take folder of ``take`` in a wizard project: the exact folder name (``03_dyn_opto``), the exact
    ``id`` of its ``take.json`` (``dyn_opto``; a folder without an id falls back to the ``plan.json``
    entry with its index) or the absolute path of a folder under ``<project>/takes``. No suffix
    matching and no paths relative to the working directory. Raises ValueError when there is no
    match or the id is ambiguous."""
    project = Path(project)
    root = project / "takes"
    p = Path(take)
    if p.is_absolute() and p.parent.exists() and root.exists() and p.parent.resolve() == root.resolve() \
            and (p / "take.json").exists():
        return p
    plan_ids = _plan_ids_by_index(project)
    hits: list[Path] = []
    for d in sorted(root.iterdir()) if root.is_dir() else []:
        if not (d / "take.json").exists():
            continue
        if take == d.name:
            return d
        tj = _read_json(d / "take.json")
        tid = tj.get("id")
        if tid is None:
            idx = tj.get("index")
            tid = plan_ids.get(int(idx)) if isinstance(idx, int) else None
        if tid is not None and take == str(tid):
            hits.append(d)
    if len(hits) == 1:
        return hits[0]
    if hits:
        raise ValueError(f"take id {take!r} is ambiguous in {root}: " + ", ".join(d.name for d in hits))
    raise ValueError(f"take {take!r} not found in {root}")


def reference_take(project: Path, mode: Optional[str] = None) -> tuple[Path, dict[str, Any], Path]:
    """``(take folder, take.json, analysis/model.json)`` of the reference ``main`` / ``main_long`` take
    that has a model. A take of the same mode as ``mode`` (``None`` = no mode) wins over other
    references. Raises ValueError when there is none."""
    from . import wizard_engine as we
    best: Optional[tuple[int, Path, dict[str, Any], Path]] = None
    for d in we._take_dirs(project):
        tj = _read_json(d / "take.json")
        mj = d / "analysis" / "model.json"
        if tj.get("probe") not in ("main", "main_long") or not we._is_reference(project, tj) or not mj.exists():
            continue
        rank = 0 if we._take_mode(d, tj) == mode else 1
        if best is None or rank < best[0]:
            best = (rank, d, tj, mj)
    if best is None:
        raise ValueError(f"{project}: no analysed reference take (analysis/model.json)")
    return best[1], best[2], best[3]


def reference_static_model(project: Path, mode: Optional[str] = None) -> tuple[Path, Optional[str]]:
    """Path of the static model (``model.json`` of the reference main / main_long take, preferring the
    take of ``mode``) and the id of that take; falls back to ``reference_model.json``."""
    from . import wizard_engine as we
    try:
        _, tj, mj = reference_take(project, mode)
        return mj, str(tj.get("id"))
    except ValueError:
        pass
    fb = we._reference_model_for(project, mode)
    if fb is None:
        raise ValueError(f"{project}: no analysed reference take (analysis/model.json) and no reference_model.json")
    return fb, None


def trace_cache_key(take_dir: Path, manifest: Path, analysis: Optional[Path] = None, code: str = "") -> str:
    """Cache key of a take's traces: recorded.wav size + mtime, the hash of the probe manifest and (when
    given) of the take's analysis json (its alignment and rested gain define the trace). ``code`` is a
    version token of the trace construction (``opto_fit.TRACE_CODE`` for the dynamics trace): bumping it
    makes older cached traces, and the fits cached under the key, rebuild."""
    import hashlib
    st = (Path(take_dir) / "recorded.wav").stat()
    h = hashlib.sha1(f"{st.st_size}:{st.st_mtime_ns}:{code}:".encode())
    h.update(Path(manifest).read_bytes())
    if analysis is not None and Path(analysis).exists():
        h.update(Path(analysis).read_bytes())
    return h.hexdigest()[:12]


def _cache_name(cache: Path, prefix: str, take_id: str, key: str) -> str:
    """``<take id>_<key>``; npz files of the same take with another key (older recordings) are removed."""
    cache.mkdir(parents=True, exist_ok=True)
    for old in cache.glob(f"{prefix}_{take_id}_" + "[0-9a-f]" * 12 + ".npz"):
        if old.name != f"{prefix}_{take_id}_{key}.npz":
            old.unlink(missing_ok=True)
    return f"{take_id}_{key}"


def static_for_topology(model_path: Path, static: Any, topology: Optional[str]) -> Any:
    """``static`` with the static fit of ``topology`` ("feedforward" | "feedback"; None / "auto" keeps
    it). The take analysis next to ``model_path`` (``analysis.json``) holds the model of both topologies
    (Revision 10); raises ValueError when the requested one is not there."""
    if topology in (None, "", "auto") or static.topology == topology:
        return static
    if topology not in ("feedforward", "feedback"):
        raise ValueError(f"topology must be auto, feedforward or feedback (got {topology!r})")
    from .analysis import load_analysis, model_for_topology
    ap = Path(model_path).parent / "analysis.json"
    m = model_for_topology(load_analysis(ap), topology) if ap.exists() else None
    if m is None:
        raise ValueError(f"{model_path}: the take analysis has no {topology} model (analyse the take again)")
    return m


def build_project_trace(project: str | Path, take_id: str, scratch: Optional[str | Path] = None,
                        topology: Optional[str] = None) -> tuple[of.Trace, Any, dict[str, Any]]:
    """``(Trace, static CompressorParams, info)`` of a wizard dynamics take.

    The trace is built from the take's ``analysis/dynamics.json``, its ``recorded.wav`` and the probe
    wav / manifest named in ``take.json`` (the reduced dynamics probe, ``session_probes/gen_N/``;
    paths are re-rooted by ``wizard_engine.resolve_take_path``); the static curve is the reference
    take's ``analysis/model.json`` (the take of the dynamics take's mode). The 1 ms trace is cached in
    ``scratch`` (default ``<project>/cache``) under take id + recorded.wav size/mtime + manifest hash + the trace code version."""
    project = Path(project)
    take_dir = resolve_project_take(project, take_id)
    tj = _read_json(take_dir / "take.json")
    if tj.get("probe") != "dynamics":
        raise ValueError(f"{take_dir.name}: probe kind {tj.get('probe')!r}, expected 'dynamics'")

    from . import wizard_engine as we
    probe, manifest = we.resolve_take_path(project, tj["probe_wav"]), we.resolve_take_path(project, tj["probe_manifest"])
    analysis = take_dir / "analysis" / "dynamics.json"
    recorded = take_dir / "recorded.wav"
    for f in (probe, manifest, analysis, recorded):
        if not f.exists():
            raise FileNotFoundError(f)
    mode = we._take_mode(take_dir, tj)
    model_path, ref_id = reference_static_model(project, mode)
    static = static_for_topology(model_path, of._static_for(model_path), topology)
    cache = Path(scratch) if scratch is not None else project / "cache"
    key = trace_cache_key(take_dir, manifest, analysis, of.TRACE_CODE)
    name = _cache_name(cache, "trace", str(tj.get("id") or take_dir.name), key)
    tr = of.build_trace(project, name, cache, dynamics_analysis=analysis, probe_wav=probe,
                        recorded_wav=recorded, manifest_path=manifest)
    tr = of.to_cell_units(tr, static)       # fit data in the units of the static curve (auto_makeup 0: no-op)
    info = {"project": str(project), "take": take_dir.name, "take_id": tj.get("id"), "mode": mode,
            "probe_wav": str(probe), "probe_manifest": str(manifest), "recorded": str(recorded),
            "analysis": str(analysis), "static_model": str(model_path), "reference_take": ref_id,
            "cache_key": key, "topology": "feedback" if of.is_feedback(static) else "feedforward",
            "n_seconds": tr.n * DT, "n_train": int(tr.train_idx.size),
            "n_holdout": int(tr.holdout_idx.size)}
    return tr, static, info


def build_reference_main_trace(project: str | Path, static: Any, mode: Optional[str] = None,
                               scratch: Optional[str | Path] = None,
                               log: Callable[[str], None] = _NOLOG) -> tuple[of.MainTrace, dict[str, Any]]:
    """``(MainTrace, info)`` of the reference ``main`` / ``main_long`` take of ``mode``: the main-probe
    trace of the joint fit (``opto_fit.build_main_trace`` on the wizard take's probe, recording and
    analysis). Cached like :func:`build_project_trace`."""
    from . import wizard_engine as we
    project = Path(project)
    d, tj, _ = reference_take(project, mode)
    probe = we.resolve_take_path(project, tj["probe_wav"])
    manifest = we.resolve_take_path(project, tj["probe_manifest"])
    analysis = d / "analysis" / "analysis.json"
    recorded = d / "recorded.wav"
    for f in (probe, manifest, analysis, recorded):
        if not f.exists():
            raise FileNotFoundError(f)
    cache = Path(scratch) if scratch is not None else project / "cache"
    key = trace_cache_key(d, manifest, analysis)
    if of.is_feedback(static):      # its own cache file (the targets differ); the feed-forward name is unchanged
        name = "fb_" + _cache_name(cache, "maintrace_fb", str(tj.get("id") or d.name), key)
    else:
        name = _cache_name(cache, "maintrace", str(tj.get("id") or d.name), key)
    mt = of.build_main_trace(project, name, static, cache, log=log, probe_wav=probe, recorded_wav=recorded,
                             manifest_path=manifest, analysis_path=analysis)
    return mt, {"reference_take": tj.get("id"), "probe": tj.get("probe"), "cache_key": key,
                "n_seconds": mt.n * DT}


def fit_project_joint(tr: of.Trace, static: Any, project: str | Path, mode: Optional[str], spec: Any,
                      starts: Optional[list[tuple[dict[str, bool], list[float]]]] = None, device: Any = "auto",
                      budget_s: Optional[float] = None, objective: str = "logtime_t90",
                      seed: int = 20261128, scratch: Optional[str | Path] = None,
                      log: Callable[[str], None] = _NOLOG) -> dict[str, Any]:
    """Fit one K=3 opto variant jointly on the dynamics trace ``tr`` and the main-probe trace of the
    reference take (v2 objective: dynamics + main log-time MSE + plateau points).

    The result has the structure of :func:`fit_one` evaluated on the dynamics trace alone (so it is
    comparable with the dynamics-only fits and the plain comparison fits): ``objective_value`` is the
    dynamics-only objective of the jointly fitted parameters, ``joint_objective`` the optimised joint
    value. ``starts`` seeds the search (nested variants: ``(flags, theta)``)."""
    from .model import sine_detector_offset_db
    kind, k, flags = parse_variant(spec)
    if kind != "opto" or k != 3:
        raise ValueError("the joint fit supports K=3 sum-form variants only")
    sr = int(tr.manifest["sample_rate"])
    off = sine_detector_offset_db(static, sr)
    mt, minfo = build_reference_main_trace(project, static, mode, scratch, log=log)
    ctx = {"static": static, "tr": tr, "off": off, "mt": mt, "md": of.MainData(mt, of.SEARCH_TOL_DB),
           "sim": of.Sim(tr, static, off, of.SEARCH_TOL_DB)}
    dev = resolve_device(device)
    t0 = time.time()
    jr = fit_joint_job("", None, flags, seed, False, starts or [], device=dev, budget_s=budget_s, ctx=ctx, k=3,
                       log=log)
    v = of.make_variant("opto", 3, **flags)
    x = np.asarray(jr["theta"])
    refine = None
    if of.is_feedback(static):
        # budget_s is already the joint budget (the caller scales it by JOINT_BUDGET_FACTOR); do not scale again
        jb = budget_s if budget_s is not None else 60.0 * JOINT_BUDGET_FACTOR
        refine = of.closed_loop_refine(v, x, tr, static, off, of.REFINE_FRACTION * jb, log=log,
                                       hard_seconds=of.REFINE_HARD_FRACTION * jb, device=dev)
        x = refine["x"]
    sim = of.Sim(tr, static, off)
    d = of.unpack(v, x)
    f = of.Problem([tr], [sim], weighting=objective).rmse(v, d)
    f_tf = f
    res = of.evaluate(v, x, tr, sim)
    res["bic_plain_mse"] = res["bic"]
    res.update(of.info_criteria(f * f, int(tr.train_idx.size), v.n_params))
    try:
        res["main"] = of.evaluate_main(of.predict(v, ctx["md"].sim, d), ctx["md"])
    except Exception as exc:  # noqa: BLE001 - informational only
        res["main"] = {"error": str(exc)}
    res.update({"name": v.name, "kind": "opto", "k": 3, "dose": bool(flags.get("dose", False)),
                "objective_value": f, "joint": True, "joint_objective": jr["objective_value"],
                "theta": x.tolist(), "seconds": time.time() - t0, "evals": jr["evals"],
                "engine": f"torch:{dev}", "main_reference": minfo})
    _use_refine_score(res, refine, f_tf, tr, v)
    if refine is not None:
        res["joint_objective_note"] = "optimised before the closed-loop refinement"
    return res


def t90_vs_burst(tables: dict[str, Any]) -> list[dict[str, Any]]:
    """Matrix-cell rows (burst length, level, t90 measured / predicted, end GR) of ``cell_tables``."""
    rows = []
    for r in tables["cells"]:
        rows.append({"cell": r["cell"], "group": r["group"], "burst_ms": r["burst_ms"], "level_db": r["level_db"],
                     "t90_meas_ms": r["t90_meas"], "t90_pred_ms": r["t90_pred"],
                     "end_gr_meas_db": r["end_gr_meas"], "end_gr_pred_db": r["end_gr_pred"]})
    rows.sort(key=lambda r: (r["group"] != "matrix", r["level_db"], r["burst_ms"]))
    return rows


FIT_CODE_VERSION = 2          # bump when the fitter / simulator / objective changes (invalidates cached fits)
                              # 2: the closed-loop refinement of a feedback fit runs batched (dynamics_torch)
JOINT_BUDGET_FACTOR = 2.5     # the joint fit gets this many times the per-variant budget


def _fit_cached(cache: Optional[Path], parts: list, refit: bool, run: Callable[[], Any],
                log: Callable[[str], None] = _NOLOG, label: str = "") -> tuple[Any, bool]:
    """``(result, was_cached)``: ``run()`` unless ``<cache>/<hash of parts>.json`` holds a result for the same
    key (and not ``refit``). Results are stored as JSON (no pickle in project folders) and every result,
    cached or fresh, is the JSON round trip of ``opto_fit._jsonable`` so that consumers see the same data
    either way. A corrupt or foreign entry is ignored and refitted."""
    import hashlib
    import json
    key = hashlib.sha1(repr([FIT_CODE_VERSION] + parts).encode()).hexdigest()
    if cache is None:
        return json.loads(json.dumps(of._jsonable(run()))), False
    path = Path(cache) / (key[:20] + ".json")
    if path.exists() and not refit:
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(d, dict) and d.get("key") == key and d.get("version") == FIT_CODE_VERSION                     and isinstance(d.get("result"), dict):
                log(f"  {label}: cached")
                return d["result"], True
        except (OSError, ValueError):
            pass
    res = json.loads(json.dumps(of._jsonable(run())))
    Path(cache).mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"version": FIT_CODE_VERSION, "key": key, "result": res}), encoding="utf-8")
    tmp.replace(path)
    return res, False


def fit_project_behaviour(project: str | Path, take_id: str, form: str = "sum", variants: Optional[list] = None,
                          device: Any = "auto", budget_s: Optional[float] = None, objective: str = "logtime_t90",
                          seed: int = 20261128, plain: bool = True, scratch: Optional[str | Path] = None,
                          out_dir: Optional[str | Path] = None, model_name: Optional[str] = None,
                          log: Callable[[str], None] = _NOLOG, joint: Optional[Any] = None,
                          on_step: Optional[Callable[[str, float], None]] = None,
                          cache: bool = True, refit: bool = False,
                          topology: Optional[str] = None) -> dict[str, Any]:
    """Fit the opto release (``form`` "sum": dyn_opto, "max": dyn_auto / SSL-style) to a wizard dynamics take.

    ``variants``: names / dicts (see :func:`parse_variant`); default ``SUM_VARIANTS`` or ``MAX_VARIANTS``.
    ``budget_s``: wall seconds per variant fit (default 60; the plain single / combined comparison fits
    get at most 20 s each). ``joint``: one more K=3 sum-form variant (e.g. ``"opto K=3 +dose +lvl +hist"``)
    fitted jointly with the main-probe trace of the reference take (:func:`fit_project_joint`), seeded
    from the nested variants already fitted; a failure of the joint fit is recorded in ``joint_error``
    and does not stop the others. The joint fit gets ``JOINT_BUDGET_FACTOR`` (2.5) x ``budget_s``.
    With ``cache`` every fit result is stored in ``<project>/cache/fits/`` keyed by the trace cache key,
    form, variant, objective, budget, seed and ``FIT_CODE_VERSION`` and reused (log "cached") unless
    ``refit``. ``on_step(label, seconds)`` is called before every fit (progress). ``topology``
    ("feedforward" | "feedback"; None keeps the reference take's own static model): fits against that
    static fit; a feedback one is teacher forced (``opto_fit.teacher_forced_targets``) and its model
    carries ``topology = "feedback"``.
    Returns a dict with the per-variant ``opto_fit``-style results (``variants``), the memoryless
    comparison fits (``plain``), the ``recommended`` variant (lowest BIC, fewest parameters within 10
    BIC), its ``model`` (CompressorParams) and ``t90_vs_burst`` rows (measured vs predicted). With
    ``out_dir`` also writes ``opto_fit_project.json`` / ``.md`` and ``model_<name>_opto.json``.
    """
    if form not in ("sum", "max"):
        raise ValueError("form must be 'sum' or 'max'")
    if joint is not None and form != "sum":
        raise ValueError("the joint fit is for the sum form")
    t_all = time.time()
    dev = resolve_device(device)
    bud = 60.0 if budget_s is None else float(budget_s)
    log(f"building trace {take_id} of {Path(project).name}")
    tr, static, info = build_project_trace(project, take_id, scratch, topology)
    specs = [parse_variant(s) for s in (variants or (SUM_VARIANTS if form == "sum" else MAX_VARIANTS))]
    if form == "max" and any(k != "opto_max" for k, _, _ in specs):
        raise ValueError("form 'max' needs opto_max variants")
    if form == "sum" and any(k == "opto_max" for k, _, _ in specs):
        raise ValueError("form 'sum' does not take opto_max variants")
    oi = of.OBJECTIVES.index(objective)
    out: dict[str, Any] = {"info": info, "form": form, "objective": objective, "device": str(dev),
                           "budget_s": bud, "variants": {}, "plain": {}}
    step = on_step or (lambda label, secs: None)
    fcache = (Path(project) / "cache" / "fits") if cache else None
    base = [info["cache_key"], of._static_signature(static), form, objective, seed]
    if of.is_feedback(static):
        base.append("fb-refine-2")      # the closed-loop refinement of a feedback fit (2: min evals, refine-score ranking)
    tick = 1.0 + (of.REFINE_TICK_FRACTION if of.is_feedback(static) else 0.0)   # the refinement adds time
    out["cached"] = []
    vmap: dict[str, of.Variant] = {}
    for kind, k, flags in specs:
        dose = bool(flags.get("dose", False))
        rest = {f: x for f, x in flags.items() if f != "dose"}
        v0 = of.make_variant(kind, k, dose, **rest)
        log(f"fitting {v0.name}")

        def run(v0=v0, kind=kind, k=k, dose=dose, rest=rest):
            step(v0.name, bud * tick)
            return fit_one(tr, static, objective, oi, kind, k, dose, seed, False, device=dev, budget_s=bud,
                           log=log, **rest)
        res, was = _fit_cached(fcache, base + [v0.name, bud, dev.type], refit, run, log, v0.name)
        if was:
            out["cached"].append(v0.name)
        out["variants"][res["name"]] = res
        vmap[res["name"]] = v0
        log(f"  {res['name']}: objective {res['objective_value']:.4f}, t90 |ln| "
            f"{of._f(res['t90_error']['mean_abs_ln'], 2)}, held-out {of._f(res['holdout_rmse_db'], 3)} dB, "
            f"{res['seconds']:.0f} s")
    if joint is not None:
        jk, jkk, jflags = parse_variant(joint)
        jv = of.make_variant(jk, jkk, **jflags)
        log(f"fitting {jv.name} jointly with the main probe")
        jbud = bud * JOINT_BUDGET_FACTOR
        out["joint_budget_s"] = jbud
        starts = []
        for n, r in out["variants"].items():
            sv = vmap[n]
            if sv.kind == "opto" and sv.k == 3 and not sv.maxc and all(jflags.get(f, False) for f in
                                                                        ("dose", "lvl", "hist", "creep", "mid", "lin")
                                                                        if getattr(sv, f)):
                starts.append(({f: getattr(sv, f) for f in ("dose", "lvl", "hist", "creep", "mid", "lin")
                                if getattr(sv, f)}, r["theta"]))
        try:
            try:
                rd, rtj, _ = reference_take(Path(project), info["mode"])
                from . import wizard_engine as we
                rkey = trace_cache_key(rd, we.resolve_take_path(project, rtj["probe_manifest"]),
                                       rd / "analysis" / "analysis.json")
            except Exception:  # noqa: BLE001 - the joint fit reports the real error
                rkey = None

            def runj():
                step(jv.name + " (joint)", jbud * tick)
                return fit_project_joint(tr, static, project, info["mode"], joint, starts=starts, device=dev,
                                         budget_s=jbud, objective=objective, seed=seed, scratch=scratch, log=log)
            res, was = _fit_cached(fcache if rkey else None, base + [jv.name, "joint", jbud, dev.type, rkey],
                                   refit, runj, log, jv.name + " (joint)")
            if was:
                out["cached"].append(jv.name + " (joint)")
            out["variants"][res["name"]] = res
            vmap[res["name"]] = jv
            jlabel = ("joint objective before the closed-loop refinement"
                      if res.get("objective_kind") == "closed_loop_refine" else "joint objective")
            log(f"  {res['name']} (joint): dynamics objective {res['objective_value']:.4f} "
                f"({jlabel} {res['joint_objective']:.4f}), t90 |ln| {of._f(res['t90_error']['mean_abs_ln'], 2)}, "
                f"held-out {of._f(res['holdout_rmse_db'], 3)} dB, {res['seconds']:.0f} s")
        except Exception as exc:  # noqa: BLE001 - recorded; the other variants stay usable
            out["joint_error"] = f"{type(exc).__name__}: {exc}"
            log(f"  joint fit failed: {out['joint_error']}")
    if plain:
        for kind, k, dose in PLAIN_FORMS:
            pn = of.make_variant(kind, k, dose).name

            def runp(kind=kind, k=k, dose=dose, pn=pn):
                # the search keeps its 20 s cap; a feedback refinement gets the per-variant budget so the
                # plain baseline of the memory gate is refined as far as the memory variants
                step("plain " + pn, min(bud, 20.0) + (bud * of.REFINE_TICK_FRACTION if of.is_feedback(static) else 0.0))
                return fit_one(tr, static, objective, oi, kind, k, dose, seed, False, device=dev,
                               budget_s=min(bud, 20.0), log=log, refine_budget_s=bud)
            res, was = _fit_cached(fcache, base + ["plain", pn, min(bud, 20.0)] + ([bud] if of.is_feedback(static) else []) + [dev.type], refit, runp, log, pn)
            if was:
                out["cached"].append("plain " + pn)
            out["plain"][res["name"]] = res
            log(f"  plain {res['name']}: objective {res['objective_value']:.4f}")
    rec = of.recommend(out["variants"])
    out["recommended"] = rec
    best = out["variants"][rec]
    bv = vmap[rec]
    d = best["params"]
    model = of.to_params(bv, d, static)
    model.name = model_name or f"{info['take_id']}_{form}_opto"
    out["model"] = model
    out["t90_vs_burst"] = t90_vs_burst(best["tables"])
    out["t90_vs_burst_plain"] = {n: t90_vs_burst(r["tables"]) for n, r in out["plain"].items()}
    out["seconds_total"] = time.time() - t_all
    if out_dir is not None:
        write_project_outputs(out, out_dir, model_name or info["take_id"])
    return out


def format_project_report(rep: dict[str, Any]) -> str:
    f = of._f
    info = rep["info"]
    L = [f"# Opto fit of {info['take']} ({rep['form']} form)", "",
         f"Project `{Path(info['project']).name}`, take `{info['take_id']}`; static curve from reference take "
         f"`{info['reference_take']}` (`{info['static_model']}`). Trace {info['n_seconds']:.0f} s at 1 ms, "
         f"{info['n_train']} training samples, {info['n_holdout']} held out. Engine: torch on `{rep['device']}`, "
         f"{rep['budget_s']:.0f} s per variant, objective `{rep['objective']}`, total {rep['seconds_total']:.0f} s.", "",
         "| fit | params | objective | train RMSE dB | held-out RMSE dB | t90 mean/max abs ln | flags |",
         "|---|---|---|---|---|---|---|"]
    for grp, rows in (("opto", rep["variants"]), ("plain", rep["plain"])):
        for n, r in rows.items():
            te = r["t90_error"]
            L.append(f"| {grp}: {n}{' (joint with main probe)' if r.get('joint') else ''} | {r['n_params']} | {r['objective_value']:.4f} | {r['train_rmse_db']:.3f} | "
                     f"{f(r['holdout_rmse_db'], 3)} | {f(te['mean_abs_ln'], 2)} / {f(te['max_abs_ln'], 2)} | "
                     f"{'; '.join(r['flags']) or '-'} |")
    L += ["", f"**Recommended opto variant: {rep['recommended']}.**", "",
          f"Parameters: {of._ptxt(rep['variants'][rep['recommended']]['params'])}", "",
          "## t90 after the burst (ms) versus burst length: predicted vs measured", "",
          "| cell | group | burst ms | level dBFS | t90 measured | t90 predicted | end GR meas | end GR pred |"
          + "".join(f" {n} t90 |" for n in rep["plain"]),
          "|---|---|---|---|---|---|---|---|" + "---|" * len(rep["plain"])]
    plain_rows = {n: {r["cell"]: r for r in rows} for n, rows in rep["t90_vs_burst_plain"].items()}
    for r in rep["t90_vs_burst"]:
        L.append(f"| {r['cell']} | {r['group']} | {r['burst_ms']} | {r['level_db']:g} | {f(r['t90_meas_ms'], 0)} | "
                 f"{f(r['t90_pred_ms'], 0)} | {f(r['end_gr_meas_db'], 2)} | {f(r['end_gr_pred_db'], 2)} |"
                 + "".join(f" {f(plain_rows[n].get(r['cell'], {}).get('t90_pred_ms'), 0)} |" for n in rep["plain"]))
    return "\n".join(L) + "\n"


def write_project_outputs(rep: dict[str, Any], out_dir: str | Path, model_name: str) -> list[Path]:
    import json
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mp = out / f"model_{model_name}_opto.json"
    mp.write_text(json.dumps(rep["model"].to_dict(), indent=2), encoding="utf-8")
    jp = out / "opto_fit_project.json"
    jp.write_text(json.dumps(of._jsonable({k: v for k, v in rep.items() if k != "model"}), indent=1),
                  encoding="utf-8")
    rp = out / "opto_fit_project.md"
    rp.write_text(format_project_report(rep), encoding="utf-8")
    return [mp, jp, rp]
