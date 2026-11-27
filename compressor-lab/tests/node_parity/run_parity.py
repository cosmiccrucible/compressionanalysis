"""Parity test: CompLensCore.h (C++) against complens.model (Python reference).

Builds parity_main.cpp with MSVC into <workspace>/scratch/obj/complens_parity/,
renders a synthetic programme through the Python UniversalCompressor and the C++
core (block sizes 512 and 37) for the six validation models plus synthetic
variants (including the v2 release law, a version 1 array and the fitted
release-shape models found under scratch/release_shape), and prints one row per case.

Pass: max abs output error <= 1e-3 and max GR error <= 0.05 dB for both block
sizes. Exit code 0 only if every case passes.

Run from compressor-lab:  python tests/node_parity/run_parity.py [-k substring]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
REPO = HERE.parents[2]
WORKSPACE = HERE.parents[3]
SCRATCH = WORKSPACE / "scratch"
OBJ = SCRATCH / "obj" / "complens_parity"
TMP = SCRATCH / "complens_parity"
sys.path.insert(0, str(LAB))

from complens.model import CompressorParams, UniversalCompressor  # noqa: E402
from complens import node_format  # noqa: E402
from complens.node_format import encode  # noqa: E402

SR = 48000
OUT_TOL = 1e-3
GR_TOL = 0.05
MG_TOL = 1e-4   # linear gain, getBlockMinGain vs min over python GR history
BLOCKS = (512, 37)


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------

def find_vcvars() -> Path:
    candidates = []
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) \
        / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if vswhere.exists():
        try:
            out = subprocess.run([str(vswhere), "-latest", "-products", "*", "-property",
                                  "installationPath"], capture_output=True, text=True).stdout.strip()
            if out:
                candidates.append(Path(out.splitlines()[0]))
        except OSError:
            pass
    candidates.append(Path(r"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools"))
    for c in candidates:
        v = c / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
        if v.exists():
            return v
    raise SystemExit("MSVC vcvars64.bat not found (vswhere / VS 18 BuildTools)")


def build() -> Path:
    OBJ.mkdir(parents=True, exist_ok=True)
    exe = OBJ / "parity_main.exe"
    bat = OBJ / "build.bat"
    src = HERE / "parity_main.cpp"
    bat.write_text(
        "@echo off\r\n"
        f'call "{find_vcvars()}" >nul\r\n'
        f'cl /nologo /O2 /std:c++17 /W4 /EHsc /D_CRT_SECURE_NO_WARNINGS /Fo"{OBJ}\\\\" /Fe"{exe}" "{src}"\r\n',
        encoding="ascii")
    r = subprocess.run(["cmd", "/c", str(bat)], capture_output=True, text=True)
    sys.stdout.write(r.stdout)
    if r.returncode != 0 or not exe.exists():
        sys.stderr.write(r.stderr)
        raise SystemExit("C++ build failed")
    if "warning" in r.stdout.lower():
        raise SystemExit("C++ build produced warnings (/W4)")
    return exe


# ---------------------------------------------------------------------------
# signals
# ---------------------------------------------------------------------------

def programme(seconds: float = 5.0, channels: int = 2, seed: int = 1) -> np.ndarray:
    """Noise bursts at stepped levels + tone + clicks; channels differ."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    out = np.zeros((n, channels))
    levels = [-40, -12, -3, -30, -6, -20, 0, -45, -9, -2]
    seg = n // len(levels)
    for c in range(channels):
        sig = np.zeros(n)
        for k, lv in enumerate(levels):
            a = k * seg
            b = (k + 1) * seg if k < len(levels) - 1 else n
            noise = rng.standard_normal(b - a)
            noise = np.convolve(noise, np.ones(4) / 4.0, mode="same")  # programme-like
            amp = 10 ** ((lv - 6.0 * c) / 20.0) * 0.3
            tone = np.sin(2 * np.pi * (110.0 * (c + 1)) * t[a:b])
            sig[a:b] = amp * (0.7 * noise + 1.2 * tone)
        for pos in (int(0.31 * n), int(0.62 * n)):
            sig[pos:pos + 40] += 0.8 * np.hanning(40) * (1 if c == 0 else -0.5)
        out[:, c] = sig
    return np.clip(out, -1.5, 1.5)


def key_signal(channels: int, seconds: float = 5.0) -> np.ndarray:
    """A different signal to use as an external key: pulsed low tone + hiss."""
    rng = np.random.default_rng(7)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    pulse = (np.sin(2 * np.pi * 2.0 * t) > 0.3).astype(float)
    pulse = np.convolve(pulse, np.ones(200) / 200.0, mode="same")
    out = np.zeros((n, channels))
    for c in range(channels):
        out[:, c] = 0.5 * pulse * np.sin(2 * np.pi * (55.0 + 20 * c) * t) \
            + 0.05 * rng.standard_normal(n)
    return out


# ---------------------------------------------------------------------------
# cases
# ---------------------------------------------------------------------------

def load_models() -> dict[str, CompressorParams]:
    models = {}
    for p in sorted((REPO / "validation_runs").glob("*/analysis/model.json")):
        models[p.parent.parent.name] = CompressorParams.from_dict(
            json.loads(p.read_text(encoding="utf-8")))
    if len(models) != 6:
        raise SystemExit(f"expected 6 validation models, found {len(models)}")
    return models


def R(p: CompressorParams, **kw) -> CompressorParams:
    return dataclasses.replace(p, **kw)


def tanh_table(n: int, drive: float) -> list[float]:
    xs = np.linspace(-1.0, 1.0, n)
    return [float(v) for v in np.tanh(drive * xs) / math.tanh(drive)]


class Case:
    def __init__(self, name, params, channels=2, sidechain=None, cpp_args=(), note="",
                 cpp_params=None, v1=False):
        self.name = name
        self.params = params            # Python reference model
        self.cpp_params = cpp_params    # model sent to C++ (default: same)
        self.channels = channels
        self.sidechain = sidechain      # number of sidechain channels or None
        self.cpp_args = list(cpp_args)
        self.note = note
        self.v1 = v1                    # send a version 1 array (no extension block)


def to_v1(data: list[float]) -> list[float]:
    """The version 1 form of a version 2 array: same layout, no extension block."""
    return [data[0], float(node_format.VERSION_1), float(node_format.LENGTH_V1)]         + data[3:node_format.LENGTH_V1]


def fitted_cases() -> list[Case]:
    """Models fitted by the release-shape work, if present in scratch."""
    out = []
    root = SCRATCH / "release_shape"
    for path in sorted(root.glob("*/model_*.json")):
        try:
            p = CompressorParams.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError, KeyError):
            continue
        out.append(Case(f"fit/{path.parent.name}/{path.stem[6:]}", p,
                        note=f"tau {p.release_ms:.4g} r {p.release_lin_db_s:.4g}"))
    return out


def build_cases(models: dict[str, CompressorParams]) -> list[Case]:
    cases = [Case(f"val/{k}", v) for k, v in models.items()]
    bus = models["bus_auto"]
    fet = models["fet_10"]
    lala = models["lala_medium"]
    taus = [[0.0, 900.0], [4.0, 500.0], [8.0, 250.0], [14.0, 90.0], [24.0, 30.0]]
    cases += [
        Case("feedback topology", R(bus, topology="feedback")),
        Case("feedback + rms", R(fet, topology="feedback")),
        Case("sc source output", R(lala, sidechain_source="output")),
        Case("program release (taus)", R(lala, release_mode="program", release_taus_ms=taus)),
        Case("program release, 20 taus", R(lala, release_mode="program",
             release_taus_ms=[[i * 1.2, 900.0 * math.exp(-i * 0.18)] for i in range(20)]),
             note="table resampled to 16"),
        Case("dual release", R(bus, release_mode="dual", release_fast_ms=20.0,
                               release_slow_ms=600.0, release_fast_fraction=0.4, hold_ms=15.0)),
        Case("auto release", R(bus, release_mode="auto", release_fast_ms=30.0,
                               release_slow_ms=900.0, release_memory_ms=3000.0,
                               release_auto_depth=0.8, release_auto_curve=1.5)),
        Case("link mean", R(bus, stereo_link="mean")),
        Case("link sum", R(bus, stereo_link="sum")),
        Case("link independent", R(bus, stereo_link="independent")),
        Case("rms detector + hold", R(lala, detector="rms", rms_window_ms=25.0, hold_ms=30.0)),
        Case("output tanh", R(bus, output_stage="tanh", output_drive=2.0)),
        Case("output clip", R(bus, output_stage="clip", clip_level=0.35)),
        Case("output table 129", R(bus, output_stage="table", output_table=tanh_table(129, 2.0),
                                   output_table_range=1.0)),
        Case("output table 33", R(bus, output_stage="table", output_table=tanh_table(33, 3.0),
                                  output_table_range=0.8)),
        Case("parametric quadratic", R(bus, curve=[], knee_db=12.0)),
        Case("parametric hard", R(bus, curve=[], knee_shape="hard")),
        Case("parametric smooth", R(bus, curve=[], knee_db=10.0, knee_shape="smooth")),
        Case("filters peak/lowshelf", R(bus, sidechain_filters=[
            {"kind": "peaking", "freq_hz": 3000.0, "q": 1.2, "gain_db": 6.0},
            {"kind": "lowshelf", "freq_hz": 200.0, "q": 0.7, "gain_db": -8.0}])),
        Case("filter highshelf", R(bus, sidechain_filters=[
            {"kind": "highshelf", "freq_hz": 4000.0, "q": 0.7, "gain_db": 9.0}])),
        Case("input gain +6 dB", R(bus, input_gain_db=6.0, makeup_db=2.0, auto_makeup=0.5, mix=0.7)),
        Case("external sc stereo", R(bus, input_gain_db=3.0), sidechain=2,
             note="input gain not on audio (python slow path)"),
        Case("external sc mono key", R(lala, input_gain_db=3.0, stereo_link="independent"),
             sidechain=1),
        Case("external sc + feedback", R(bus, topology="feedback"), sidechain=2),
        Case("3 channels", R(bus, input_gain_db=3.0), channels=3,
             note="python slow path (input gain not on audio)"),
        Case("3 channels sum", R(bus, stereo_link="sum"), channels=3),
        Case("mono", R(bus), channels=1),
        Case("mono rms indep", R(fet), channels=1),
    ]
    # Node setters in C++ against the same values set directly in Python.
    mod = R(bus, input_gain_db=3.0, threshold_db=-25.0, ratio=6.0, knee_db=10.0, attack_ms=5.0,
            release_ms=200.0, makeup_db=2.0, mix=0.8,
            sidechain_filters=[{"kind": "highpass", "freq_hz": 300.0, "q": 0.5, "gain_db": 0.0},
                               {"kind": "lowpass", "freq_hz": 8000.0, "q": 0.707, "gain_db": 0.0}])
    cases.append(Case("node setters", mod, cpp_params=bus, cpp_args=[
        "input=3", "threshold=-25", "ratio=6", "knee=10", "attack=5", "release=200",
        "makeup=2", "mix=0.8", "hpf=300", "lpf=8000"], note="setters vs modified model"))

    # Release law (format v2): linear release rate next to the exponential tau.
    cases += [
        Case("rel lin lala-like", R(lala, release_mode="single", release_ms=1.0e6,
                                    release_lin_db_s=4.3), note="tau 1e6 ms, r 4.3"),
        Case("rel lin bus_auto-like", R(bus, release_mode="single", release_ms=1635.0,
                                        release_lin_db_s=7.45), note="tau 1635, r 7.45"),
        Case("rel lin fast + hold", R(bus, release_mode="single", release_ms=105.0,
                                      release_lin_db_s=138.0, hold_ms=5.0),
             note="tau 105, r 138, hold 5"),
        Case("rel lin program", R(lala, release_mode="program", release_taus_ms=taus,
                                  release_lin_db_s=20.0), note="taus table + r 20"),
        Case("rel lin dual ignores r", R(bus, release_mode="dual", release_fast_ms=20.0,
                                         release_slow_ms=600.0, release_fast_fraction=0.4,
                                         release_lin_db_s=30.0), note="r ignored"),
    ]
    # Release knob = 0.5 x model release: tau scales by s, the rate by 1/s.
    s = 0.5
    single = R(bus, release_mode="single", release_ms=1635.0, release_lin_db_s=7.45)
    cases.append(Case("knob 0.5x single", R(single, release_ms=1635.0 * s,
                                            release_lin_db_s=7.45 / s),
                      cpp_params=single, cpp_args=[f"release={1635.0 * s}"],
                      note="tau*s, r/s"))
    prog = R(lala, release_mode="program", release_ms=900.0, release_taus_ms=taus,
             release_lin_db_s=20.0)
    cases.append(Case("knob 0.5x program", R(prog, release_ms=900.0 * s,
                                             release_taus_ms=[[g, t * s] for g, t in taus],
                                             release_lin_db_s=20.0 / s),
                      cpp_params=prog, cpp_args=[f"release={900.0 * s}"],
                      note="taus*s, r/s"))
    cases.append(Case("v1 array (r = 0)", R(bus, release_mode="single", release_ms=700.0),
                      cpp_params=R(bus, release_mode="single", release_ms=700.0,
                                   release_lin_db_s=9.0), v1=True,
                      note="extension dropped, r must be 0"))
    cases += fitted_cases()
    return cases


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------

def f32write(path: Path, a: np.ndarray) -> None:
    np.ascontiguousarray(a, dtype="<f4").tofile(path)


def f32read(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype="<f4")


def run_case(exe: Path, case: Case, idx: int) -> dict:
    TMP.mkdir(parents=True, exist_ok=True)
    ch = case.channels
    x = programme(channels=ch).astype(np.float32).astype(np.float64)
    sc = None
    if case.sidechain:
        sc = key_signal(case.sidechain).astype(np.float32).astype(np.float64)

    t0 = time.time()
    ref, gr_ref = UniversalCompressor(case.params, SR, ch).process(x, sidechain=sc, record_gr=True)
    py_s = time.time() - t0

    cpp_params = case.cpp_params if case.cpp_params is not None else case.params
    stem = TMP / f"c{idx:02d}"
    model_f = stem.with_suffix(".model.f32")
    in_f = stem.with_suffix(".in.f32")
    sc_f = stem.with_suffix(".sc.f32")
    arr = encode(cpp_params)
    if case.v1:
        arr = to_v1(arr)
    f32write(model_f, np.asarray(arr, dtype=np.float32))
    f32write(in_f, x)
    extra = list(case.cpp_args)
    if sc is not None:
        f32write(sc_f, sc)
        extra.append(f"sc={sc_f}:{case.sidechain}")

    res = {"name": case.name, "py_s": py_s, "blocks": {}}
    outs = []
    for block in BLOCKS:
        out_f = stem.with_suffix(f".out{block}.f32")
        gr_f = stem.with_suffix(f".gr{block}.f32")
        r = subprocess.run([str(exe), str(model_f), str(in_f), str(out_f), str(gr_f),
                            str(SR), str(ch), str(block)] + extra,
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"{case.name}: parity_main failed: {r.stderr}")
        y = f32read(out_f).reshape(-1, ch).astype(np.float64)
        g = f32read(gr_f).reshape(-1, ch).astype(np.float64)
        outs.append(y)
        err = float(np.max(np.abs(y - ref)))
        gerr = float(np.max(np.abs(g - gr_ref)))
        corr = float(np.corrcoef(y.ravel(), ref.ravel())[0, 1]) if np.std(ref) > 0 else 1.0
        mg = float(r.stdout.split("minGain")[1].split()[0])
        # getBlockMinGain (min over blocks) against the Python GR history
        mgerr = abs(mg - 10 ** (-float(np.max(gr_ref)) / 20.0))
        res["blocks"][block] = {"err": err, "gerr": gerr, "corr": corr, "mgerr": mgerr}
    res["block_diff"] = float(np.max(np.abs(outs[0] - outs[1])))
    res["max_gr"] = float(np.max(gr_ref))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", default="", help="only run cases whose name contains this")
    args = ap.parse_args()
    exe = build()
    models = load_models()
    cases = [c for c in build_cases(models) if args.k in c.name]
    print()
    hdr = (f"{'case':34s} {'corr':>10s} {'maxabs512':>10s} {'maxabs37':>10s} "
           f"{'grErr512':>9s} {'grErr37':>9s} {'blkdiff':>8s} {'mgErr':>8s} {'maxGR':>6s}  result")
    print(hdr)
    print("-" * len(hdr))
    failed = 0
    for i, case in enumerate(cases):
        r = run_case(exe, case, i)
        b0, b1 = r["blocks"][BLOCKS[0]], r["blocks"][BLOCKS[1]]
        ok = all(b["err"] <= OUT_TOL and b["gerr"] <= GR_TOL
                 and b["mgerr"] <= MG_TOL for b in (b0, b1))
        failed += 0 if ok else 1
        corr = min(b0["corr"], b1["corr"])
        note = ("  " + case.note) if case.note else ""
        print(f"{r['name']:34s} {corr:10.7f} {b0['err']:10.2e} {b1['err']:10.2e} "
              f"{b0['gerr']:9.2e} {b1['gerr']:9.2e} {r['block_diff']:8.1e} {b0['mgerr']:8.1e} {r['max_gr']:6.1f}  "
              f"{'PASS' if ok else 'FAIL'}{note}")
        sys.stdout.flush()
    print(f"\n{len(cases) - failed}/{len(cases)} passed "
          f"(tol: output {OUT_TOL:g}, GR {GR_TOL:g} dB)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
