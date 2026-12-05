"""Python UniversalCompressor against CompLensCore.h (C++) for the Revision 9 DSP, Analogue Stereo
(per-channel component-tolerance L/R variant), on a stereo probe.

Builds cpp_parity.cpp with MSVC (/W4, no JUCE) into <workspace>/scratch/obj/cpp_parity/ (via
release_parity.build_driver), renders the deterministic stereo probe of rev8_parity (the two
channels carry different programme material and levels) through both implementations with the
switch on (all nine terms non-zero: make_offsets at tolerance 0.05, and an "x4" case with the
log offsets multiplied by 4 so that every term is far above the numerical noise) and compares

  * the gain reduction (GR RMS difference, dB; pass <= 0.05 dB) and
  * the output samples (RMS of the difference relative to the Python output RMS, dB; pass <= -80 dB).

Cases: every release mode (single with hold and linear release, program, dual, legacy auto, opto sum,
opto max, opto with all refinements), the stereo links max / mean / sum (linked) and independent, a
model with hysteresis, GR distortion, a tanh output stage, an RMS detector and auto makeup, a
run-time switch (toggled at frames of the stream), a mono stream (offsets ignored) and, for the
switch off, bit-identity: C++ with offsets present and the switch off against C++ on the same
model without offsets (the version 4 array) and Python off against Python without offsets
(optionally also against another build, ``--head-exe``, the C++ driver of the version 4 build).

Two Python references per case as in rev8_parity: "exact" (Python's generic loop, the key passed as
a sidechain equal to the input, so the same gain computer as the C++ core is evaluated sample by
sample) and "lut" (the fast path with its 0.05 dB level -> GR table).

"effect dB" = the variant's own effect: the output difference of Python (exact) with the switch on
from the same model with the switch off, relative to the output RMS; "|GR L-R|" is the GR RMS
difference between the channels of the Python render (it shows that L and R really differ).

The generated headers (export.generate_cpp_header and generate_snex_header, SNEX compiled as plain C++ against
header_snex_shim.h) render the same variant from the baked offsets. They are tested on models reduced to the static
part the headers reproduce exactly (rp.parametric; plus a "full" model with hysteresis, GR distortion, tanh, RMS
detector and auto makeup) against Python's two references with the same limits, for every release code path of the
headers (plain, hold + linear release, program table, dual, legacy auto, opto sum / max / refined, the extended
code), the four links, x4 offsets and the switch (model flag, parameter, run time); with the switch off the header
renders bit-identically the header of the model without offsets, and a mono stream ignores the offsets. Feedback
topology models (single, hold + linear release, program, dual, opto, full) are tested with the variant on (the
analogue loop) and off (the plain loop); their exact reference is Python's generic loop run sample by sample with
the feedback value passed as the key.

Run from compressor-lab:  python tools/cpp_parity/rev9_parity.py [--seconds 5] [-k substring]
                          [--head-exe path/to/older/cpp_parity.exe] [--what core|headers|all]
Output audio goes to scratch/rev9/dsp/parity/.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
REPO = LAB.parent
WORKSPACE = REPO.parent
OUT = WORKSPACE / "scratch" / "rev9" / "dsp" / "parity"
for q in (str(LAB), str(HERE)):
    if q not in sys.path:
        sys.path.insert(0, q)

import release_parity as rp  # noqa: E402
import rev8_parity as r8  # noqa: E402

from complens import node_format  # noqa: E402
from complens.analog_stereo import apply_variant  # noqa: E402
from complens.model import ANALOG_DB_TERMS, CompressorParams, UniversalCompressor  # noqa: E402

SR = r8.SR
GR_TOL = r8.GR_TOL
OUT_TOL = r8.OUT_TOL
NODE_LINK = r8.NODE_LINK
stereo_probe = r8.stereo_probe
rel_db = r8.rel_db
SEED = 20261204
TOLERANCE = 0.05
# The generated headers compute in float32 (the plain release code also its coefficients: a 37 ms attack
# coefficient is off by 1e-4 relative), so even the headers of models WITHOUT offsets are only
# -73.6 .. -83.7 dB (output RMS difference re the output) from the Python model; the column "base" of the header
# table is that figure. The GR limit is the one of the core (0.05 dB; measured <= 3e-3 dB); the output limit of the
# headers is -70 dB, the -80 dB of the core is met by the double-precision paths (opto) and the offset-free headers.
HEADER_OUT_TOL = -70.0


def run_cpp(params: CompressorParams, x: np.ndarray, analog: int | None = None,
            antoggles: list[tuple[int, int]] | None = None, link: int | None = None,
            block: int = 512, exe: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(output, GR) of the C++ core. ``analog`` is the node Analogue Stereo value (None = the
    model's), ``antoggles`` run-time switches [(frame, value)]."""
    import soundfile as sf
    exe = exe or rp.build_driver()
    tmp = Path(tempfile.mkdtemp(prefix="rev9_", dir=str(WORKSPACE / "scratch")))
    model_f, in_w, out_w, gr_f = (tmp / "m.f32", tmp / "in.wav", tmp / "out.wav", tmp / "gr.f32")
    np.asarray(node_format.encode(params), dtype="<f4").tofile(model_f)
    sf.write(str(in_w), x.astype(np.float32), SR, subtype="FLOAT")
    args = [str(exe), str(model_f), str(in_w), str(out_w), str(gr_f), f"block={block}"]
    if link is not None:
        args.append(f"link={link}")
    if analog is not None:
        args.append(f"analog={analog}")
    if antoggles:
        args.append("antoggle=" + ",".join(f"{f}:{v}" for f, v in antoggles))
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"cpp_parity failed: {r.stderr}")
    y, _ = sf.read(str(out_w), dtype="float64", always_2d=True)
    g = np.fromfile(gr_f, dtype="<f4").reshape(-1, x.shape[1]).astype(np.float64)
    for f in (model_f, in_w, out_w, gr_f):
        f.unlink(missing_ok=True)
    tmp.rmdir()
    return y, g


def digest(y: np.ndarray, g: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(y).tobytes() + np.ascontiguousarray(g).tobytes()).hexdigest()


def _exact_feedback(u: UniversalCompressor, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Python's generic loop (the exact gain computer) for a feedback model: a passed key replaces the
    feedback value, so the loop runs sample by sample with the key = the feedback value (u.fb_state, the
    previous dry * gc), which is what the loop itself would detect without a key."""
    y = np.empty_like(x, dtype=np.float64)
    g = np.empty((len(x), x.shape[1]), dtype=np.float64)
    for i in range(len(x)):
        yi, gi = u.process(x[i:i + 1], sidechain=u.fb_state.copy()[None, :], record_gr=True)
        y[i] = yi[0]
        g[i] = gi[0]
    return y, g


def run_python(params: CompressorParams, x: np.ndarray, exact: bool, analog: bool | None = None,
               toggles: list[tuple[int, int]] | None = None) -> tuple[np.ndarray, np.ndarray]:
    u = UniversalCompressor(params, SR, x.shape[1])
    fb_exact = exact and params.topology == "feedback"
    if analog is not None:
        u.set_analog_stereo(analog)
    bounds = [0] + [f for f, _ in (toggles or [])] + [len(x)]
    ys, gs = [], []
    for k in range(len(bounds) - 1):
        if k > 0:
            u.set_analog_stereo(bool(toggles[k - 1][1]))
        a, b = bounds[k], bounds[k + 1]
        if b > a:
            # the generic loop (exact gain computer) is taken whenever a sidechain is passed
            if fb_exact:
                y, g = _exact_feedback(u, x[a:b])
            else:
                y, g = u.process(x[a:b], sidechain=(x[a:b] if exact else None), record_gr=True)
            ys.append(y)
            gs.append(g)
    return np.concatenate(ys), np.concatenate(gs)


def exaggerate(offsets: dict, k: float = 4.0) -> dict:
    """The offsets with every dB term and every log factor multiplied by ``k``."""
    return {side: {t: (v * k if t in ANALOG_DB_TERMS else math.exp(k * math.log(v)))
                   for t, v in terms.items()} for side, terms in offsets.items()}


def feedforward(p: CompressorParams) -> CompressorParams:
    """The model with the static part the exact reference reproduces (key = input)."""
    return dataclasses.replace(p, topology="feedforward", sidechain_source="input", input_gain_db=0.0,
                               hysteresis_db=0.0, gr_dist_enabled=False, mix=1.0, output_stage="none",
                               stereo_link="max", analog_stereo=False, analog_offsets={})


def base_models() -> dict[str, CompressorParams]:
    base = r8.base_model()
    R = dataclasses.replace
    hw = rp.hardware_models()
    syn = rp.synthetic_models()
    return {
        "single": base,
        "single + hold + linear release": R(base, hold_ms=10.0, release_lin_db_s=20.0),
        "program release": R(feedforward(syn["program"]), release_lin_db_s=10.0),
        "dual": feedforward(syn["dual"]),
        "legacy auto": feedforward(syn["legacy_auto"]),
        "opto sum (la2a)": feedforward(CompressorParams.from_dict(hw["la2a_opto"])),
        "opto max (ssl)": feedforward(CompressorParams.from_dict(hw["ssl_max"])),
        "opto refined (ssl k3 histmid)": feedforward(CompressorParams.from_dict(hw["ssl_k3_histmid"])),
        "full (gr dist, hysteresis, tanh, rms, auto makeup)": R(
            base, **r8.GD, gr_dist_enabled=True, hysteresis_db=2.0, output_stage="tanh",
            output_drive=2.0, detector="rms", rms_window_ms=20.0, auto_makeup=0.2, makeup_db=2.0),
    }


def cases() -> list[tuple[str, CompressorParams, dict]]:
    """(name, model with offsets and analog_stereo True, options)."""
    R = dataclasses.replace
    models = base_models()
    out = []
    for name, m in models.items():
        out.append((name, R(apply_variant(m, TOLERANCE, SEED), analog_stereo=True), {}))
    base = models["single"]
    for link in ("mean", "sum", "independent"):
        out.append((f"single, link {link}",
                    R(apply_variant(R(base, stereo_link=link), TOLERANCE, SEED), analog_stereo=True), {}))
    out.append(("single, link sum via node parameter",
                R(apply_variant(base, TOLERANCE, SEED), analog_stereo=True), {"link": "sum"}))
    for name in ("single", "dual", "opto sum (la2a)", "full (gr dist, hysteresis, tanh, rms, auto makeup)"):
        v = apply_variant(models[name], TOLERANCE, SEED)
        out.append((f"x4 offsets: {name}", R(v, analog_stereo=True, analog_offsets=exaggerate(v.analog_offsets)), {}))
    v = apply_variant(base, TOLERANCE, SEED)
    out.append(("switched by the node (model flag off)", R(v, analog_stereo=False), {"analog": 1}))
    out.append(("run-time switch (off/on/off)", R(v, analog_stereo=False),
                {"toggles": "thirds"}))
    return out


def run(seconds: float, only: str = "", head_exe: Path | None = None) -> tuple[list[dict], list[dict]]:
    x = stereo_probe(seconds)
    OUT.mkdir(parents=True, exist_ok=True)
    import soundfile as sf
    rows = []
    n = len(x)
    for name, p, opt in cases():
        if only not in name:
            continue
        an = opt.get("analog")
        link = opt.get("link")
        toggles = None
        if opt.get("toggles") == "thirds":
            # the model flag is off; switch on at n/3, off again at 2n/3
            toggles = [(n // 3, 1), (2 * n // 3, 0)]
        pp = dataclasses.replace(p, stereo_link=link) if link else p
        yc, gc = run_cpp(p, x, analog=an, antoggles=toggles, link=NODE_LINK[link] if link else None)
        row = {"name": name}
        off = dataclasses.replace(pp, analog_stereo=False)
        for kind, exact in (("exact", True), ("lut", False)):
            yp, gp = run_python(pp, x, exact, analog=(bool(an) if an is not None else None), toggles=toggles)
            d = gc - gp
            row[f"gr_rms_{kind}"] = float(np.sqrt(np.mean(d * d)))
            row[f"gr_max_{kind}"] = float(np.max(np.abs(d)))
            row[f"out_db_{kind}"] = rel_db(yc - yp, yp)
            if kind == "exact":
                yo, _ = run_python(off, x, True)
                row["effect_db"] = rel_db(yp - yo, yo)
                row["max_gr"] = float(np.max(gp))
                row["gr_diff_lr"] = float(np.sqrt(np.mean((gp[:, 0] - gp[:, 1]) ** 2)))
                tag = "".join(ch if ch.isalnum() else "_" for ch in name)[:48]
                sf.write(str(OUT / f"{tag}_python.wav"), yp.astype(np.float32), SR, subtype="FLOAT")
                sf.write(str(OUT / f"{tag}_cpp.wav"), yc.astype(np.float32), SR, subtype="FLOAT")
        row["ok"] = (row["gr_rms_exact"] <= GR_TOL and row["gr_rms_lut"] <= GR_TOL
                     and row["out_db_exact"] <= OUT_TOL and row["effect_db"] > -80.0)
        rows.append(row)
    return rows, off_checks(x, only, head_exe)


def off_checks(x: np.ndarray, only: str, head_exe: Path | None) -> list[dict]:
    """Switch off (or no offsets) is bit-identical: C++ (offsets, switch off) against C++ on the
    version 4 array of the same model (and against ``head_exe`` when given), Python likewise;
    a mono stream ignores the offsets."""
    R = dataclasses.replace
    res = []
    for name, m in base_models().items():
        if only not in "off " + name:
            continue
        v = R(apply_variant(m, TOLERANCE, SEED), analog_stereo=False)       # offsets present, switch off
        plain = R(m, analog_stereo=False, analog_offsets={})
        assert node_format.encode(plain)[1] <= 4.0
        yc, gc = run_cpp(v, x)
        yp0, gp0 = run_cpp(plain, x)
        row = {"name": f"off: {name}", "cpp_off_vs_plain": digest(yc, gc) == digest(yp0, gp0)}
        if head_exe is not None:
            yh, gh = run_cpp(plain, x, exe=head_exe)
            row["cpp_plain_vs_head"] = digest(yp0, gp0) == digest(yh, gh)
        ypy, gpy = run_python(v, x, False)
        ypy0, gpy0 = run_python(plain, x, False)
        row["py_off_vs_plain"] = bool(np.array_equal(ypy, ypy0) and np.array_equal(gpy, gpy0))
        xm = x[:, :1]
        on = R(v, analog_stereo=True)
        ym, gm = run_cpp(on, xm)
        ym0, gm0 = run_cpp(plain, xm)
        ymp, gmp = run_python(on, xm, False)
        ymp0, gmp0 = run_python(plain, xm, False)
        row["mono_ignored"] = bool(digest(ym, gm) == digest(ym0, gm0)
                                   and np.array_equal(ymp, ymp0) and np.array_equal(gmp, gmp0))
        row["ok"] = all(v_ for k, v_ in row.items() if k not in ("name",))
        res.append(row)
    return res


# ---------------------------------------------------------------------------
# generated headers (generate_cpp_header / generate_snex_header), compiled as plain C++
# ---------------------------------------------------------------------------

def header_models() -> dict[str, CompressorParams]:
    """base_models() reduced to the static part the generated headers reproduce exactly (no measured
    curve, no sidechain filter, quadratic knee, peak detector, no output stage: rp.parametric), plus a
    "full" model with hysteresis, GR distortion, a tanh output stage, an RMS detector (10 ms, the
    window of the SNEX core) and auto makeup."""
    R = dataclasses.replace
    out = {}
    for name, m in base_models().items():
        if name.startswith("full"):
            continue
        out[name] = rp.parametric(m)
    out["full (gr dist, hysteresis, tanh, rms, auto makeup)"] = R(
        rp.parametric(base_models()["single"]), **r8.GD, gr_dist_enabled=True, hysteresis_db=2.0,
        output_stage="tanh", output_drive=2.0, detector="rms", rms_window_ms=10.0, auto_makeup=0.2, makeup_db=2.0)
    return out


def header_cases() -> list[tuple[str, CompressorParams, dict]]:
    """(name, model with offsets and analog_stereo True, options): every release code path of the headers
    (single, single + hold + linear release, program table, dual, legacy auto, opto sum, opto max,
    opto with all refinements), the four stereo links, x4 offsets, the node switch and a run-time switch."""
    R = dataclasses.replace
    models = header_models()
    out = []
    for name, m in models.items():
        out.append((name, R(apply_variant(m, TOLERANCE, SEED), analog_stereo=True), {}))
    base = models["single"]
    for link in ("mean", "sum", "independent"):
        out.append((f"single, link {link}",
                    R(apply_variant(R(base, stereo_link=link), TOLERANCE, SEED), analog_stereo=True), {}))
    for name in ("single", "single + hold + linear release", "program release", "dual", "legacy auto",
                 "opto sum (la2a)", "opto max (ssl)", "opto refined (ssl k3 histmid)",
                 "full (gr dist, hysteresis, tanh, rms, auto makeup)"):
        v = apply_variant(models[name], TOLERANCE, SEED)
        out.append((f"x4 offsets: {name}", R(v, analog_stereo=True, analog_offsets=exaggerate(v.analog_offsets)), {}))
    for link in ("mean", "sum", "independent"):
        v = apply_variant(R(models["opto sum (la2a)"], stereo_link=link), TOLERANCE, SEED)
        out.append((f"x4 offsets: opto sum, link {link}",
                    R(v, analog_stereo=True, analog_offsets=exaggerate(v.analog_offsets)), {}))
    v = apply_variant(base, TOLERANCE, SEED)
    out.append(("switched by the parameter (model flag off)", R(v, analog_stereo=False), {"analog": 1}))
    out.append(("run-time switch (off/on/off)", R(v, analog_stereo=False), {"toggles": "thirds"}))
    for name in FEEDBACK_HEADER_MODELS:
        fbm = R(models[name], topology="feedback")
        out.append((f"feedback: {name}", R(apply_variant(fbm, TOLERANCE, SEED), analog_stereo=True), {}))
        out.append((f"feedback, plain loop: {name}", fbm, {"plain": True}))
    fbv = apply_variant(R(models["single"], topology="feedback"), TOLERANCE, SEED)
    out.append(("feedback: x4 single", R(fbv, analog_stereo=True, analog_offsets=exaggerate(fbv.analog_offsets)), {}))
    out.append(("feedback: run-time switch (off/on/off)", R(fbv, analog_stereo=False), {"toggles": "thirds"}))
    return out


# Feedback topology header cases: every release code path family (plain, hold + linear release, program
# table, dual, opto, the full static model); "plain loop" = no offsets (processBlock), else the variant on
# (processBlockAnalog).
FEEDBACK_HEADER_MODELS = ("single", "single + hold + linear release", "program release", "dual",
                          "opto sum (la2a)", "opto max (ssl)",
                          "full (gr dist, hysteresis, tanh, rms, auto makeup)")


def _header_out(kind: str, tag: str) -> np.ndarray:
    import soundfile as sf
    y, _ = sf.read(str(rp.OBJ / f"hdr_{kind}_{tag}" / "out.wav"), dtype="float64", always_2d=True)
    return y


def run_header(kind: str, p: CompressorParams, x: np.ndarray, tag: str, analog: int | None = None,
               antoggles: list[tuple[int, int]] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(output, GR per channel) of the generated header of ``kind`` ("cpp": the header reports the mean of the
    two channels, repeated per channel; "snex": the GR the gain cell applies, per channel)."""
    g, _ = rp.render_header(p, x, [], tag, kind, analog=analog, antoggles=antoggles)
    return _header_out(kind, tag), g


def run_headers(seconds: float, only: str = "", kinds: tuple[str, ...] = ("cpp", "snex")) -> list[dict]:
    x = stereo_probe(seconds)
    n = len(x)
    rows = []
    for i, (name, p, opt) in enumerate(header_cases()):
        if only not in name:
            continue
        an = opt.get("analog")
        toggles = [(n // 3, 1), (2 * n // 3, 0)] if opt.get("toggles") == "thirds" else None
        refs = {}
        for kind_ref, exact in (("exact", True), ("lut", False)):
            yp, gp = run_python(p, x, exact, analog=(bool(an) if an is not None else None), toggles=toggles)
            refs[kind_ref] = (yp, gp)
        yo, _ = run_python(dataclasses.replace(p, analog_stereo=False), x, True)
        for kind in kinds:
            yc, gc = run_header(kind, p, x, f"r9_{i}", analog=an, antoggles=toggles)
            row = {"name": f"{kind} header: {name}"}
            for kref, (yp, gp) in refs.items():
                d = (gc[:, 0] - gp.mean(axis=1)) if kind == "cpp" else (gc - gp)
                row[f"gr_rms_{kref}"] = float(np.sqrt(np.mean(d * d)))
                row[f"gr_max_{kref}"] = float(np.max(np.abs(d)))
                row[f"out_db_{kref}"] = rel_db(yc - yp, yp)
            row["base_out_db"] = header_baseline(kind, p, x)
            yp, gp = refs["exact"]
            row["effect_db"] = rel_db(yp - yo, yo)
            row["max_gr"] = float(np.max(gp))
            row["gr_diff_lr"] = float(np.sqrt(np.mean((gp[:, 0] - gp[:, 1]) ** 2)))
            row["ok"] = (row["gr_rms_exact"] <= GR_TOL and row["gr_rms_lut"] <= GR_TOL
                         and row["out_db_exact"] <= HEADER_OUT_TOL and row["out_db_lut"] <= HEADER_OUT_TOL
                         and (opt.get("plain") or row["effect_db"] > -80.0))
            rows.append(row)
    return rows


_BASELINES: dict[tuple, float] = {}


def header_baseline(kind: str, p: CompressorParams, x: np.ndarray) -> float:
    """Output RMS difference (dB re the output) of the generated header of the model WITHOUT offsets against
    Python's fast path: the float32 accuracy the header has anyway (cached per header text and probe)."""
    from complens.export import generate_cpp_header, generate_snex_header
    plain = dataclasses.replace(p, analog_stereo=False, analog_offsets={})
    gen = generate_cpp_header if kind == "cpp" else generate_snex_header
    key = (kind, hashlib.sha1(gen(plain).encode("ascii")).hexdigest(), len(x))
    if key not in _BASELINES:
        yc, _ = run_header(kind, plain, x, "r9_base")
        yp, _ = run_python(plain, x, False)
        _BASELINES[key] = rel_db(yc - yp, yp)
    return _BASELINES[key]


def header_behaviour_checks(seconds: float = 6.0, only: str = "",
                            kinds: tuple[str, ...] = ("cpp", "snex")) -> list[dict]:
    """Models with three release behaviours (rp.three_behaviour_model and friends: fixed / auto / opto,
    program table + linear release, own attack) with the variant on and the behaviour switched at run time
    (setReleaseBehaviour, on a grid of quiet frames): the headers apply the channel's scales to the
    behaviour that is active, so the GR (mean of the channels for the C++ header, per channel for SNEX)
    and the output follow Python."""
    R = dataclasses.replace
    hw = rp.hardware_models()
    syn = rp.synthetic_models()
    models = [("3 behaviours fixed/auto(max)/opto", rp.three_behaviour_model(hw)),
              ("3 behaviours program+lin/max/opto", rp.forms_model_2(hw, syn)),
              ("3 behaviours opto default (own attack)", rp.attack_override_model(hw))]
    x = stereo_probe(max(seconds, 6.0))
    rows = []
    for j, (name, m) in enumerate(models):
        if only not in name:
            continue
        v = R(apply_variant(rp.parametric(m), TOLERANCE, SEED), analog_stereo=True)
        sw = rp.switch_schedule(rp.steady_switch_frames(v, x, len(x)), len(v.release_behaviours))
        yp, gp = rp.render_python(v, x, sw)
        for kind in kinds:
            g, _ = rp.render_header(v, x, sw, f"r9_b{j}", kind)
            yc = _header_out(kind, f"r9_b{j}")
            d = (g[:, 0] - gp.mean(axis=1)) if kind == "cpp" else (g - gp)
            row = {"name": f"{kind} header: {name}, {len(sw)} switches",
                   "gr_rms": float(np.sqrt(np.mean(d * d))), "gr_max": float(np.max(np.abs(d))),
                   "out_db": rel_db(yc - yp, yp), "max_gr": float(np.max(gp)),
                   "gr_diff_lr": float(np.sqrt(np.mean((gp[:, 0] - gp[:, 1]) ** 2)))}
            row["ok"] = bool(row["gr_rms"] <= GR_TOL and row["out_db"] <= HEADER_OUT_TOL and len(sw) >= 2
                             and row["gr_diff_lr"] > 0.05)
            rows.append(row)
    return rows


def header_off_checks(seconds: float, only: str = "", kinds: tuple[str, ...] = ("cpp", "snex")) -> list[dict]:
    """With offsets and the switch off (the model flag, or the parameter set to 0 at run time) the generated header
    renders exactly the header of the model without offsets (same output samples and GR, bit for bit);
    a mono stream ignores the offsets with the switch on."""
    R = dataclasses.replace
    x = stereo_probe(seconds)
    models = header_models()
    res = []
    for name in ("single", "single + hold + linear release", "dual", "legacy auto", "opto sum (la2a)",
                 "full (gr dist, hysteresis, tanh, rms, auto makeup)"):
        if only not in "off " + name:
            continue
        m = models[name]
        v = R(apply_variant(m, TOLERANCE, SEED), analog_stereo=False)       # offsets present, switch off
        plain = R(m, analog_stereo=False, analog_offsets={})
        for kind in kinds:
            row = {"name": f"{kind} header off: {name}"}
            y0, g0 = run_header(kind, plain, x, "r9_plain")
            y1, g1 = run_header(kind, v, x, "r9_off")
            row["off_vs_plain"] = digest(y1, g1) == digest(y0, g0)
            y2, g2 = run_header(kind, R(v, analog_stereo=True), x, "r9_on", analog=0)
            row["param_off_vs_plain"] = digest(y2, g2) == digest(y0, g0)
            y3, _ = run_header(kind, R(v, analog_stereo=True), x, "r9_on2")
            row["on_differs"] = not np.array_equal(y3, y0)
            xm = x[:, :1]
            ym0, gm0 = run_header(kind, plain, xm, "r9_plain_m")
            ym1, gm1 = run_header(kind, R(v, analog_stereo=True), xm, "r9_on_m")
            row["mono_ignored"] = digest(ym1, gm1) == digest(ym0, gm0)
            row["ok"] = all(v_ for k, v_ in row.items() if k != "name")
            res.append(row)
    return res


def print_table(rows: list[dict]) -> None:
    hdr = (f"{'case':72s} {'maxGR':>6s} {'|GR L-R|':>8s} {'GR rms exact':>12s} {'GR rms lut':>10s} "
           f"{'out dB exact':>12s} {'out dB lut':>10s} {'effect dB':>9s} {'base dB':>8s}  result")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['name']:72s} {r['max_gr']:6.1f} {r['gr_diff_lr']:8.2f} {r['gr_rms_exact']:12.2e} "
              f"{r['gr_rms_lut']:10.2e} {r['out_db_exact']:12.1f} {r['out_db_lut']:10.1f} {r['effect_db']:9.1f} "
              f"{r['base_out_db'] if 'base_out_db' in r else float('nan'):8.1f}  "
              f"{'PASS' if r['ok'] else 'FAIL'}")
    sys.stdout.flush()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("-k", default="", help="only cases whose name contains this")
    ap.add_argument("--head-exe", default="", help="C++ driver of an older (version 4) build to compare with")
    ap.add_argument("--what", choices=("core", "headers", "all"), default="all",
                    help="CompLensCore.h, the generated headers or both")
    args = ap.parse_args()
    rows, offs, hrows, hoffs, hbeh = [], [], [], [], []
    if args.what in ("core", "all"):
        rp.build_driver(force=True)
        rows, offs = run(args.seconds, args.k, Path(args.head_exe) if args.head_exe else None)
        print()
        print_table(rows)
        print("\nswitch off / no offsets / mono (True = bit-identical):")
        for r in offs:
            print("  " + r["name"] + "  " + "  ".join(f"{k}={v}" for k, v in r.items() if k not in ("name", "ok"))
                  + ("  PASS" if r["ok"] else "  FAIL"))
    if args.what in ("headers", "all"):
        hrows = run_headers(args.seconds, args.k)
        hoffs = header_off_checks(min(args.seconds, 3.0), args.k)
        hbeh = header_behaviour_checks(max(args.seconds, 6.0), args.k)
        print("\ngenerated headers:")
        print_table(hrows)
        print("\ngenerated headers, release behaviours switched at run time (variant on):")
        for r in hbeh:
            print(f"  {r['name']:70s} maxGR {r['max_gr']:5.1f}  |GR L-R| {r['gr_diff_lr']:5.2f}  GR rms {r['gr_rms']:.2e}"
                  f"  GR max {r['gr_max']:.2e}  out dB {r['out_db']:7.1f}  {'PASS' if r['ok'] else 'FAIL'}")
        print("\ngenerated headers, switch off / mono (True = bit-identical):")
        for r in hoffs:
            print("  " + r["name"] + "  " + "  ".join(f"{k}={v}" for k, v in r.items() if k not in ("name", "ok"))
                  + ("  PASS" if r["ok"] else "  FAIL"))
    rows, offs = rows + hrows, offs + hoffs + hbeh
    bad = sum(0 if r["ok"] else 1 for r in rows) + sum(0 if r["ok"] else 1 for r in offs)
    total = len(rows) + len(offs)
    print(f"\n{total - bad}/{total} passed (GR rms <= {GR_TOL} dB, output rms diff <= {OUT_TOL} dB re output "
          f"({HEADER_OUT_TOL} dB for the generated headers); off / mono: bit-identical)")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
