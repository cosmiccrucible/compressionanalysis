"""Python UniversalCompressor against CompLensCore.h (C++) for the release behaviours.

Builds cpp_parity.cpp with MSVC (cl.exe, no JUCE) into <workspace>/scratch/obj/cpp_parity/,
renders probe audio (probe_audio.probe_excerpt: wizard main-probe release bursts + programme
noise + dynamics-probe random part, 48 kHz stereo) through both implementations and compares
the gain reduction. A case is a model JSON (or a CompressorParams) and an optional release
behaviour switch schedule.

Pass: GR RMS difference <= 0.05 dB (the maximum is reported too; for the generated headers also
max <= HEADER_MAX_TOL = 0.02 dB, float precision) and, for the switching
cases: the Python state-level step at a switch is 0 (checked in the unit tests) and the
implementation matches Python around every switch: the error GR_impl - GR_python changes by
at most 0.01 dB within +-10 ms of each switch sample (window_diff). The raw sample step, the continuity
residual (switch_continuity) and the old and new local slopes are reported for information.

Run from compressor-lab:  python tools/cpp_parity/release_parity.py [--seconds 40] [-k substring]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
REPO = LAB.parent
WORKSPACE = REPO.parent
OBJ = WORKSPACE / "scratch" / "obj" / "cpp_parity"
for q in (str(LAB), str(HERE)):
    if q not in sys.path:
        sys.path.insert(0, q)

from probe_audio import SR, probe_excerpt  # noqa: E402

from complens import node_format  # noqa: E402
from complens.model import (RELEASE_BLOCK_FIELDS, CompressorParams,  # noqa: E402
                            UniversalCompressor, _field_default)

HW = REPO / "validation_runs" / "hardware"
RMS_TOL = 0.05
STEP_TOL = 0.01
# Generated headers keep float32 state and (except the release recursion, which the extended code
# computes in double) float32 coefficients: whole-file max |GR_header - GR_python| must stay below
# 0.02 dB (long single releases are the worst case); the GR RMS limit and the 0.01 dB error step
# at a switch (window_diff) are the same as for the core.
HEADER_MAX_TOL = 0.02
SWITCH_PERIOD_S = 2.0


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------

def find_vcvars() -> Optional[Path]:
    cands = []
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) \
        / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if vswhere.exists():
        try:
            out = subprocess.run([str(vswhere), "-latest", "-products", "*", "-property",
                                  "installationPath"], capture_output=True, text=True).stdout.strip()
            if out:
                cands.append(Path(out.splitlines()[0]))
        except OSError:
            pass
    cands.append(Path(r"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools"))
    for c in cands:
        v = c / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
        if v.exists():
            return v
    return None


def build_driver(force: bool = False) -> Path:
    """Compile cpp_parity.cpp (warnings are errors for the test: /W4 must be clean)."""
    exe = OBJ / "cpp_parity.exe"
    src = HERE / "cpp_parity.cpp"
    core = REPO / "hise" / "ThirdParty" / "src" / "CompLensCore.h"
    if not force and exe.exists() and exe.stat().st_mtime > max(src.stat().st_mtime, core.stat().st_mtime):
        return exe
    vc = find_vcvars()
    if vc is None:
        raise RuntimeError("MSVC vcvars64.bat not found")
    OBJ.mkdir(parents=True, exist_ok=True)
    bat = OBJ / "build.bat"
    bat.write_text("@echo off\r\n"
                   f'call "{vc}" >nul\r\n'
                   f'cl /nologo /O2 /std:c++17 /W4 /EHsc /D_CRT_SECURE_NO_WARNINGS /Fo"{OBJ}\\\\" '
                   f'/Fe"{exe}" "{src}"\r\n', encoding="ascii")
    r = subprocess.run(["cmd", "/c", str(bat)], capture_output=True, text=True)
    if r.returncode != 0 or not exe.exists():
        raise RuntimeError("C++ build failed:\n" + r.stdout + r.stderr)
    if "warning" in r.stdout.lower():
        raise RuntimeError("C++ build produced warnings:\n" + r.stdout)
    return exe


def cpp_available() -> bool:
    return sys.platform == "win32" and find_vcvars() is not None


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------

def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def block_of(d: dict, attack: bool = False, **meta) -> dict:
    """A release behaviour block from a model dict: only the release fields that differ from the
    dataclass default (an absent field takes the default, so this is the same behaviour) and the
    attack_ms override only when ``attack`` is true (absent = the model's top-level attack)."""
    b = {k: d[k] for k in RELEASE_BLOCK_FIELDS
         if k in d and k != "attack_ms" and d[k] != _field_default(k)}
    if attack and "attack_ms" in d:
        b["attack_ms"] = d["attack_ms"]
    b["release_mode"] = d.get("release_mode", "single")
    b.update(meta)
    return b


def with_behaviours(base: dict, blocks: dict[str, dict], default: str = "") -> CompressorParams:
    d = dict(base)
    d["release_behaviours"] = blocks
    d["release_default"] = default
    return CompressorParams.from_dict(d)


def hardware_models() -> dict[str, dict]:
    return {
        "la2a_single": load_json(HW / "la2a_15min_s2" / "model_la2a.json"),
        "la2a_opto": load_json(HW / "la2a_15min_s2" / "model_la2a_opto.json"),
        "ssl_single": load_json(HW / "ssl_mono" / "model_ssl.json"),
        "ssl_max": load_json(HW / "ssl_mono" / "model_ssl_opto.json"),
        "ssl_k3_histmid": load_json(HW / "ssl_mono" / "model_ssl_opto_joint_k3.json"),
    }


def synthetic_models() -> dict[str, CompressorParams]:
    bus = CompressorParams.from_dict(next(iter(
        load_json(p) for p in sorted((REPO / "validation_runs").glob("*/analysis/model.json"))
        if p.parent.parent.name == "bus_auto")))
    R = dataclasses.replace
    return {
        "dual": R(bus, release_mode="dual", release_fast_ms=20.0, release_slow_ms=600.0,
                  release_fast_fraction=0.4, hold_ms=15.0),
        "legacy_auto": R(bus, release_mode="auto", release_fast_ms=30.0, release_slow_ms=900.0,
                         release_memory_ms=3000.0, release_auto_depth=0.8, release_auto_curve=1.5),
        "program": R(bus, release_mode="program",
                     release_taus_ms=[[0.0, 900.0], [4.0, 500.0], [8.0, 250.0], [14.0, 90.0],
                                      [24.0, 30.0]]),
    }


def three_behaviour_model(hw: dict[str, dict]) -> CompressorParams:
    """SSL base: fixed (single tau), auto (max form, own attack), opto (K=3 sum, all variants)."""
    ssl, mx, k3 = hw["ssl_single"], hw["ssl_max"], hw["ssl_k3_histmid"]
    return with_behaviours(ssl, {
        "fixed": block_of(ssl, measured=True, source="ref"),
        "auto": block_of(mx, attack=True, measured=True, source="dyn_auto"),
        "opto": block_of(k3, attack=True, measured=False, source="inferred"),
    }, default="fixed")


def attack_override_model(hw: dict[str, dict]) -> CompressorParams:
    """Regression: the default behaviour (opto, own attack 87.8 ms) has an attack override and the
    other blocks omit it (they inherit the model's top-level attack). Every block must render with
    its resolved attack in every implementation (the encoder writes it per block)."""
    la, op = hw["la2a_single"], hw["la2a_opto"]
    return with_behaviours(la, {
        "opto": block_of(op, attack=True, measured=True, source="ref"),
        "fixed": block_of(la, measured=False, source="inferred"),
        "auto": block_of(dict(la, release_mode="dual", release_fast_ms=40.0, release_slow_ms=900.0,
                              release_fast_fraction=0.5), measured=False),
    }, default="opto")


def forms_model_1(hw: dict[str, dict], syn: dict[str, CompressorParams]) -> CompressorParams:
    """dual -> legacy auto -> opto sum (the mapping to dual / auto / opto)."""
    d = syn["dual"].to_dict()
    a = syn["legacy_auto"].to_dict()
    o = hw["la2a_opto"]
    return with_behaviours(d, {
        "fixed": block_of(d, measured=True), "auto": block_of(a, measured=True),
        "opto": block_of(o, attack=True, measured=True)}, default="fixed")


def forms_model_2(hw: dict[str, dict], syn: dict[str, CompressorParams]) -> CompressorParams:
    """program + lin -> max form -> opto sum (K=3 dose + level + hist)."""
    p = dict(syn["program"].to_dict(), release_lin_db_s=12.0)
    return with_behaviours(p, {
        "fixed": block_of(p, measured=True), "auto": block_of(hw["ssl_max"], attack=True, measured=True),
        "opto": block_of(hw["la2a_opto"], attack=True, measured=True)}, default="fixed")


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------

def render_python(params: CompressorParams, x: np.ndarray,
                  switches: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    u = UniversalCompressor(params, SR, x.shape[1])
    outs, grs = [], []
    bounds = [0] + [f for f, _ in switches] + [len(x)]
    for k in range(len(bounds) - 1):
        if k > 0:
            u.set_release_behaviour(switches[k - 1][1])
        a, b = bounds[k], bounds[k + 1]
        if b > a:
            o, g = u.process(x[a:b], record_gr=True)
            outs.append(o)
            grs.append(g)
    return np.concatenate(outs), np.concatenate(grs)


def render_cpp(params: CompressorParams, x: np.ndarray, switches: list[tuple[int, int]],
               block: int = 512, tag: str = "case") -> tuple[np.ndarray, np.ndarray]:
    import soundfile as sf
    exe = build_driver()
    tmp = Path(tempfile.mkdtemp(prefix="cpp_parity_", dir=str(WORKSPACE / "scratch"))) \
        if (WORKSPACE / "scratch").exists() else Path(tempfile.mkdtemp())
    model_f, in_w, out_w, gr_f = (tmp / "m.f32", tmp / "in.wav", tmp / "out.wav", tmp / "gr.f32")
    np.asarray(node_format.encode(params), dtype="<f4").tofile(model_f)
    xf = x.astype(np.float32)
    sf.write(str(in_w), xf, SR, subtype="FLOAT")
    args = [str(exe), str(model_f), str(in_w), str(out_w), str(gr_f), f"block={block}"]
    if switches:
        args.append("switch=" + ",".join(f"{f}:{i}" for f, i in switches))
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"cpp_parity failed for {tag}: {r.stderr}")
    y, _ = sf.read(str(out_w), dtype="float64", always_2d=True)
    g = np.fromfile(gr_f, dtype="<f4").reshape(-1, x.shape[1]).astype(np.float64)
    for f in (model_f, in_w, out_w, gr_f):
        f.unlink(missing_ok=True)
    tmp.rmdir()
    return y, g


def switch_steps(gr: np.ndarray, switches: list[tuple[int, int]]) -> list[float]:
    """|GR[s] - GR[s-1]| (dB, channel 0) at every switch sample s."""
    return [float(abs(gr[f, 0] - gr[f - 1, 0])) for f, _ in switches]


def switch_continuity(gr: np.ndarray, switches: list[tuple[int, int]]) -> list[dict]:
    """Continuity at every switch sample s (dB, channel 0).

    raw   = GR[s] - GR[s-1]                      the raw sample step
    old   = GR[s-1] - GR[s-2]                    slope of the old law just before the switch
    new   = GR[s+1] - GR[s]                      slope of the new law just after it
    cont  = |GR[s] - (GR[s-1] + new)|            jump not explained by the new law's own slope
    (GR_continuation = GR[s-1] + new: what the new law produces from the mapped state, one
    sample on, extrapolated back by its own slope.) The state-level step is 0 by construction
    (map_release_state sets the gain reduction to the old value; asserted in the unit tests)."""
    out = []
    for f, _ in switches:
        g = gr[:, 0]
        raw = float(g[f] - g[f - 1])
        old = float(g[f - 1] - g[f - 2])
        new = float(g[f + 1] - g[f]) if f + 1 < len(g) else raw
        out.append({"raw": raw, "old": old, "new": new, "cont": abs(g[f] - (g[f - 1] + new))})
    return out


def max_continuity(gr: np.ndarray, switches: list[tuple[int, int]]) -> dict:
    """Worst switch of switch_continuity (largest cont) with its raw step and slopes."""
    c = switch_continuity(gr, switches)
    w = max(c, key=lambda d: d["cont"])
    return {"cont": float(w["cont"]), "raw": abs(w["raw"]), "old": w["old"], "new": w["new"],
            "raw_max": max(abs(d["raw"]) for d in c)}


def window_diff(gp: np.ndarray, gi: np.ndarray, switches: list[tuple[int, int]],
                ms: float = 10.0) -> float:
    """Error introduced by the switch: with e = GR_impl - GR_python (dB, channel 0), the max of
    |e[n] - e[s-1]| for n within +-ms of every switch sample s (e[s-1] = the error just before
    the switch). The absolute error is covered by the whole-file RMS / max checks."""
    w = int(ms * 0.001 * SR)
    e = gi[:, 0] - gp[:, 0]
    worst = 0.0
    for f, _ in switches:
        a, b = max(0, f - w), min(len(e), f + w + 1)
        worst = max(worst, float(np.max(np.abs(e[a:b] - e[f - 1]))))
    return worst


def steady_switch_frames(params: CompressorParams, x: np.ndarray, n_frames: int,
                         period_s: float = SWITCH_PERIOD_S, window_s: float = 0.4) -> list[int]:
    """Switch frames on the ``period_s`` grid, each moved (within +-window_s) to where the GR
    of every behaviour (rendered without switching) moves least over +-1 ms. The first sample
    after a switch follows the new behaviour's own law, so a switch inside a transient shows
    that law's natural slope, not a step introduced by the switch."""
    n = len(UniversalCompressor(params, SR, 1).release_behaviours())
    grs = [render_python(dataclasses.replace(params, release_default=name), x[:n_frames], [])[1][:, 0]
           for name in UniversalCompressor(params, SR, 1).release_behaviours()]
    slope = np.max([np.abs(np.diff(g, prepend=g[0])) for g in grs], axis=0)
    w = int(0.001 * SR)
    kern = np.ones(2 * w + 1)
    local = np.convolve(slope, kern, mode="same")     # summed |dGR| over +-1 ms
    frames = []
    k = 1
    while k * period_s * SR + window_s * SR < n_frames - w:
        nom = int(k * period_s * SR)
        a, b = nom - int(window_s * SR), nom + int(window_s * SR)
        frames.append(a + int(np.argmin(local[a:b])))
        k += 1
    del n
    return frames


# ---------------------------------------------------------------------------
# generated headers (generate_cpp_header / generate_snex_header)
# ---------------------------------------------------------------------------

def parametric(p: CompressorParams) -> CompressorParams:
    """The model with the static part the generated headers reproduce exactly (no measured
    curve, no sidechain filter, quadratic knee, peak detector, no output stage), so a GR
    comparison isolates the release behaviour code."""
    kw = dict(curve=[], ratio_curve=[], sidechain_filters=[], knee_shape="quadratic", detector="peak",
              topology="feedforward", output_stage="none", stereo_link="max", mix=1.0,
              input_gain_db=0.0, threshold_db=-30.0, ratio=4.0, knee_db=6.0)
    return dataclasses.replace(p, **kw)


def _vcvars_cl(src: Path, exe: Path, incdir: Path, extra: str = "") -> None:
    vc = find_vcvars()
    if vc is None:
        raise RuntimeError("MSVC vcvars64.bat not found")
    bat = exe.with_suffix(".bat")
    bat.write_text("@echo off\r\n"
                   f'call "{vc}" >nul\r\n'
                   f'cl /nologo /O2 /std:c++17 /W3 /EHsc /D_CRT_SECURE_NO_WARNINGS {extra} /I"{incdir}" '
                   f'/Fo"{exe.parent}\\\\" /Fe"{exe}" "{src}"\r\n', encoding="ascii")
    r = subprocess.run(["cmd", "/c", str(bat)], capture_output=True, text=True)
    if r.returncode != 0 or not exe.exists():
        raise RuntimeError("build failed:\n" + r.stdout + r.stderr)
    if "warning" in r.stdout.lower():
        raise RuntimeError("build produced warnings:\n" + r.stdout)


def render_header(params: CompressorParams, x: np.ndarray, switches: list[tuple[int, int]],
                  tag: str, kind: str = "cpp", analog: Optional[int] = None,
                  antoggles: Optional[list[tuple[int, int]]] = None) -> tuple[np.ndarray, np.ndarray]:
    """GR through the generated header: kind "cpp" = generate_cpp_header, "snex" =
    generate_snex_header (compiled against a small SNEX shim, header_snex_shim.h). The output
    audio is left in <obj>/hdr_<kind>_<tag>/out.wav. ``analog`` sets the Analogue Stereo switch after
    prepare, ``antoggles`` [(frame, value)] switches it at run time (a model with analog_offsets)."""
    import soundfile as sf
    from complens.export import _ext_info, generate_cpp_header, generate_snex_header
    d = OBJ / f"hdr_{kind}_{tag}"
    d.mkdir(parents=True, exist_ok=True)
    if kind == "cpp":
        text = generate_cpp_header(params)
        (d / "UniversalCompressor.h").write_text(text, encoding="ascii")
        src, extra = HERE / "header_driver.cpp", ("/DCPP_HAS_BEHAVIOURS" if _ext_info(params) else "")
    else:
        text = generate_snex_header(params)
        (d / "universal_compressor.h").write_text(text, encoding="ascii")
        src, extra = HERE / "snex_driver.cpp", f"/I\"{HERE}\" " + ("/DCPP_HAS_BEHAVIOURS " if _ext_info(params) else "") \
            + ("/DSNEX_HAS_ANALOG" if params.analog_offsets else "")
    exe = d / "drv.exe"
    # the driver is rebuilt only when the header, the driver source, the shim or the flags changed
    import hashlib
    key = hashlib.sha1((text + extra).encode("ascii") + src.read_bytes()
                       + (HERE / "header_snex_shim.h").read_bytes()).hexdigest()
    keyf = d / "drv.key"
    if not (exe.exists() and keyf.exists() and keyf.read_text() == key):
        exe.unlink(missing_ok=True)
        _vcvars_cl(src, exe, d, extra)
        keyf.write_text(key)
    in_w, out_w, gr_f = d / "in.wav", d / "out.wav", d / "gr.f32"
    sf.write(str(in_w), x.astype(np.float32), SR, subtype="FLOAT")
    args = [str(exe), str(in_w), str(out_w), str(gr_f)]
    if switches:
        args.append("switch=" + ",".join(f"{f}:{i}" for f, i in switches))
    if analog is not None:
        args.append(f"analog={analog}")
    if antoggles:
        args.append("antoggle=" + ",".join(f"{f}:{v}" for f, v in antoggles))
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"header driver failed for {tag}: {r.stderr}")
    g = np.fromfile(gr_f, dtype="<f4").reshape(-1, x.shape[1]).astype(np.float64)
    return g, g


def header_cases(seconds: float, kind: str = "cpp") -> list[dict]:
    """Generated header against the Python renderer (static part made exactly reproducible)."""
    x = probe_excerpt(seconds)
    hw = hardware_models()
    syn = synthetic_models()
    P = CompressorParams.from_dict
    cases = [("single", P(hw["la2a_single"])), ("single + lin", dataclasses.replace(
                P(hw["ssl_single"]), release_ms=1635.0, release_lin_db_s=7.45)),
             ("dual", syn["dual"]), ("legacy auto", syn["legacy_auto"]), ("program (taus)", syn["program"]),
             ("opto sum K=3 +dose +lvl +hist", P(hw["la2a_opto"])), ("opto max K=2", P(hw["ssl_max"])),
             ("opto sum K=3 +histmid", P(hw["ssl_k3_histmid"]))]
    rows = []
    for i, (name, p) in enumerate(cases):
        p = parametric(p)
        _, gp = render_python(p, x, [])
        gc, _ = render_header(p, x, [], f"c{i}", kind)
        d = gc - gp
        rows.append({"name": f"{kind} header: {name}", "rms": float(np.sqrt(np.mean(d * d))),
                     "max": float(np.max(np.abs(d))), "max_gr": float(np.max(gp)), "n_switch": 0,
                     "ok": float(np.sqrt(np.mean(d * d))) <= RMS_TOL and float(np.max(np.abs(d))) <= HEADER_MAX_TOL})
    for j, (name, p) in enumerate([("3 behaviours fixed/auto(max)/opto", three_behaviour_model(hw)),
                                    ("3 behaviours dual/legacy auto/opto", forms_model_1(hw, syn)),
                                    ("3 behaviours program+lin/max/opto", forms_model_2(hw, syn)),
                                    ("3 behaviours opto default (own attack)", attack_override_model(hw))]):
        p = parametric(p)
        frames = steady_switch_frames(p, x, len(x))
        sw = switch_schedule(frames, len(p.release_behaviours))
        _, gp = render_python(p, x, sw)
        gc, _ = render_header(p, x, sw, f"s{j}", kind)
        d = gc - gp
        rms = float(np.sqrt(np.mean(d * d)))
        rows.append({"name": f"{kind} header: {name}, 2 s", "rms": rms, "max": float(np.max(np.abs(d))),
                     "max_gr": float(np.max(gp)), "n_switch": len(sw),
                     "step_py": max(switch_steps(gp, sw)), "step_cpp": max(switch_steps(gc, sw)),
                     "cont_py": max_continuity(gp, sw), "cont_cpp": max_continuity(gc, sw),
                     "win": window_diff(gp, gc, sw),
                     "ok": rms <= RMS_TOL and float(np.max(np.abs(d))) <= HEADER_MAX_TOL
                     and window_diff(gp, gc, sw) <= STEP_TOL})
    return rows


# ---------------------------------------------------------------------------
# cases
# ---------------------------------------------------------------------------

def compare(name: str, params: CompressorParams, x: np.ndarray,
            switches: Optional[list[tuple[int, int]]] = None, block: int = 512) -> dict:
    sw = switches or []
    _, gp = render_python(params, x, sw)
    _, gc = render_cpp(params, x, sw, block=block, tag=name)
    d = (gc - gp)
    res = {"name": name, "rms": float(np.sqrt(np.mean(d * d))), "max": float(np.max(np.abs(d))),
           "max_gr": float(np.max(gp)), "n_switch": len(sw)}
    if sw:
        res["step_py"] = max(switch_steps(gp, sw))
        res["step_cpp"] = max(switch_steps(gc, sw))
        res["cont_py"] = max_continuity(gp, sw)
        res["cont_cpp"] = max_continuity(gc, sw)
        res["win"] = window_diff(gp, gc, sw)
    ok = res["rms"] <= RMS_TOL
    if sw:
        ok = ok and res["win"] <= STEP_TOL
    res["ok"] = ok
    return res


def switch_schedule(frames: list[int], n_behaviours: int) -> list[tuple[int, int]]:
    """Cycle through the behaviours: index 1, 2, 0, 1, ... at the given frames."""
    return [(f, (i + 1) % n_behaviours) for i, f in enumerate(frames)]


def run_all(seconds: float, only: str = "") -> list[dict]:
    x = probe_excerpt(seconds)
    hw = hardware_models()
    syn = synthetic_models()
    P = CompressorParams.from_dict
    single = [("single (la2a, tau)", P(hw["la2a_single"])), ("single (ssl, tau)", P(hw["ssl_single"])),
              ("dual", syn["dual"]), ("legacy auto", syn["legacy_auto"]), ("program", syn["program"])]
    opto = [("opto sum K=3 +dose +lvl +hist (la2a)", P(hw["la2a_opto"])),
            ("opto max K=2 (ssl)", P(hw["ssl_max"])),
            ("opto sum K=3 +histmid (ssl joint)", P(hw["ssl_k3_histmid"]))]
    switching = [("3 behaviours fixed/auto(max)/opto, 2 s", three_behaviour_model(hw)),
                 ("3 behaviours dual/legacy auto/opto, 2 s", forms_model_1(hw, syn)),
                 ("3 behaviours program+lin/max/opto, 2 s", forms_model_2(hw, syn)),
                 ("3 behaviours opto default (own attack), 2 s", attack_override_model(hw))]
    out = []
    for name, p in single + opto:
        if only in name:
            out.append(compare(name, p, x))
    for name, p in switching:
        if only not in name:
            continue
        frames = steady_switch_frames(p, x, len(x))
        sw = switch_schedule(frames, len(p.release_behaviours))
        r = compare(name, p, x, sw)
        # the same schedule on the nominal 2 s grid (no steady-region placement)
        nom = [int(k * SWITCH_PERIOD_S * SR) for k in range(1, len(frames) + 1)]
        sw2 = switch_schedule(nom, len(p.release_behaviours))
        _, g2 = render_python(p, x, sw2)
        r["step_grid_py"] = max(switch_steps(g2, sw2))
        r["cont_grid_py"] = max_continuity(g2, sw2)["cont"]
        out.append(r)
    return out


def print_table(rows: list[dict]) -> None:
    hdr = (f"{'case':44s} {'GR rms dB':>10s} {'GR max dB':>10s} {'maxGR':>6s} {'sw':>3s} "
           f"{'win dB':>8s} {'raw py':>8s} {'raw c++':>8s} {'cont py':>8s} {'cont c++':>8s} {'slope old/new (c++)':>20s}  result")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        d = f"{'-':>8s}"
        wn = f"{r['win']:8.1e}" if "win" in r else d
        sp = f"{r['step_py']:8.1e}" if "step_py" in r else d
        sc = f"{r['step_cpp']:8.1e}" if "step_cpp" in r else d
        cp = f"{r['cont_py']['cont']:8.1e}" if "cont_py" in r else d
        cc = f"{r['cont_cpp']['cont']:8.1e}" if "cont_cpp" in r else d
        sl = (f"{r['cont_cpp']['old']:9.1e}/{r['cont_cpp']['new']:9.1e}" if "cont_cpp" in r else f"{'-':>20s}")
        print(f"{r['name']:44s} {r['rms']:10.2e} {r['max']:10.2e} {r['max_gr']:6.1f} {r['n_switch']:3d} "
              f"{wn} {sp} {sc} {cp} {cc} {sl}  {'PASS' if r['ok'] else 'FAIL'}")
    sys.stdout.flush()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("-k", default="", help="only cases whose name contains this")
    ap.add_argument("--headers", choices=("cpp", "snex"), default=None,
                    help="test the generated header (generate_cpp_header / generate_snex_header) "
                         "instead of CompLensCore")
    args = ap.parse_args()
    if args.headers:
        rows = header_cases(args.seconds, args.headers)
        print()
        print_table(rows)
        bad = sum(0 if r["ok"] else 1 for r in rows)
        print(f"\n{len(rows) - bad}/{len(rows)} passed (GR rms <= {RMS_TOL} dB, switch window diff <= {STEP_TOL} dB)")
        return 1 if bad else 0
    build_driver(force=True)
    rows = run_all(args.seconds, args.k)
    print()
    print_table(rows)
    bad = sum(0 if r["ok"] else 1 for r in rows)
    print(f"\n{len(rows) - bad}/{len(rows)} passed (GR rms <= {RMS_TOL} dB, switch window diff <= {STEP_TOL} dB)")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
