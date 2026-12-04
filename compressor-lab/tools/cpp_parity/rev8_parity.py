"""Python UniversalCompressor against CompLensCore.h (C++) for the Revision 8 DSP: hysteresis,
gain-reduction distortion (on and off) and the four stereo links, on a stereo probe.

Builds cpp_parity.cpp with MSVC (/W4, no JUCE) into <workspace>/scratch/obj/cpp_parity/ (via
release_parity.build_driver), renders a deterministic stereo probe (the two channels carry
different programme material and levels) through both implementations and compares

  * the gain reduction (GR RMS difference, dB; pass <= 0.05 dB) and
  * the output samples (RMS of the difference relative to the Python output RMS, dB; pass <= -80 dB).

Two Python references are used per case. "exact" renders Python's generic loop (the key is passed
as an external sidechain equal to the input, so the same gain computer as the C++ core is
evaluated sample by sample); "lut" is Python's fast path, which uses a 0.05 dB level -> GR table
(the C++ core evaluates the gain computer directly), so its difference includes the table error.
Both must pass the GR limit; the output limit is checked against "exact".

"effect dB" = the feature's own effect: the output difference of the case (Python, exact) from the same
model with hysteresis and GR distortion off, relative to the output RMS (it shows that a case
is not trivial).

Run from compressor-lab:  python tools/cpp_parity/rev8_parity.py [--seconds 8] [-k substring]
Output audio (the C++ and Python renders of every case) goes to scratch/rev8/dsp/parity/.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
REPO = LAB.parent
WORKSPACE = REPO.parent
OUT = WORKSPACE / "scratch" / "rev8" / "dsp" / "parity"
for q in (str(LAB), str(HERE)):
    if q not in sys.path:
        sys.path.insert(0, q)

import release_parity as rp  # noqa: E402

from complens import node_format  # noqa: E402
from complens.model import CompressorParams, UniversalCompressor  # noqa: E402

SR = 48000
GR_TOL = 0.05          # dB, GR RMS difference
OUT_TOL = -80.0        # dB, output RMS difference relative to the output RMS
NODE_LINK = {"max": 0, "mean": 1, "sum": 2, "independent": 3}   # node enum (core setStereoLink)


def stereo_probe(seconds: float = 8.0, sr: int = SR) -> np.ndarray:
    """(n, 2) float64 probe, deterministic. L: noise with a random level walk (-34 .. -4 dBFS
    peak, 250 ms steps, a 1 kHz sine every other step). R: independent noise and a 1.3 kHz sine
    with the same walk but 3 steps shifted and 9 dB lower, so the channels differ in level
    and in time."""
    n = int(seconds * sr)
    t = np.arange(n) / sr
    step = int(0.25 * sr)
    k = n // step + 4
    rng = np.random.default_rng(20261204)
    lv = rng.uniform(-34.0, -4.0, k)
    walk_l = np.repeat(lv, step)[:n]
    walk_r = np.repeat(np.roll(lv, 3) - 9.0, step)[:n]

    def chan(walk, seed, f):
        r = np.random.default_rng(seed)
        noise = r.standard_normal(n)
        noise = np.convolve(noise, np.ones(8) / 8.0, mode="same")
        noise /= max(np.max(np.abs(noise)), 1e-9)
        tone = np.sin(2.0 * np.pi * f * t)
        sel = np.repeat((np.arange(k) % 2).astype(float), step)[:n]
        return (noise * (1.0 - sel) + tone * sel) * 10.0 ** (walk / 20.0)

    return np.stack([chan(walk_l, 1, 1000.0), chan(walk_r, 2, 1300.0)], axis=1)


def run_cpp(params: CompressorParams, x: np.ndarray, link: int | None = None,
            grdist: int | None = None, toggles: list[tuple[int, int]] | None = None,
            block: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """(output, GR) of the C++ core. ``link`` is the node Stereo Link value, ``grdist`` the node
    GR Distortion value (None = the model's)."""
    import soundfile as sf
    exe = rp.build_driver()
    tmp = Path(tempfile.mkdtemp(prefix="rev8_", dir=str(WORKSPACE / "scratch")))
    model_f, in_w, out_w, gr_f = (tmp / "m.f32", tmp / "in.wav", tmp / "out.wav", tmp / "gr.f32")
    np.asarray(node_format.encode(params), dtype="<f4").tofile(model_f)
    sf.write(str(in_w), x.astype(np.float32), SR, subtype="FLOAT")
    args = [str(exe), str(model_f), str(in_w), str(out_w), str(gr_f), f"block={block}"]
    if link is not None:
        args.append(f"link={link}")
    if grdist is not None:
        args.append(f"grdist={grdist}")
    if toggles:
        args.append("grtoggle=" + ",".join(f"{f}:{v}" for f, v in toggles))
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"cpp_parity failed: {r.stderr}")
    y, _ = sf.read(str(out_w), dtype="float64", always_2d=True)
    g = np.fromfile(gr_f, dtype="<f4").reshape(-1, x.shape[1]).astype(np.float64)
    for f in (model_f, in_w, out_w, gr_f):
        f.unlink(missing_ok=True)
    tmp.rmdir()
    return y, g


def run_python(params: CompressorParams, x: np.ndarray, exact: bool,
               grdist: bool | None = None) -> tuple[np.ndarray, np.ndarray]:
    u = UniversalCompressor(params, SR, x.shape[1])
    if grdist is not None:
        u.set_gr_dist(grdist)
    # the generic loop (exact gain computer) is taken whenever a sidechain is passed
    y, g = u.process(x, sidechain=(x if exact else None), record_gr=True)
    return y, g


def header_check(params: CompressorParams, x: np.ndarray, kind: str, tag: str) -> dict:
    """Generated header (kind "cpp" = generate_cpp_header, "snex" = generate_snex_header, compiled
    as plain C++) against Python's fast path. ``params`` should be rp.parametric(...) (the static
    part the headers reproduce exactly). The C++ header driver reports the mean GR of the two
    channels, the SNEX driver each channel's GR. Returns GR RMS / max difference (dB) and the
    output RMS difference relative to the Python output (dB)."""
    import soundfile as sf
    g, _ = rp.render_header(params, x, [], tag, kind)
    y, _ = sf.read(str(rp.OBJ / f"hdr_{kind}_{tag}" / "out.wav"), dtype="float64", always_2d=True)
    yp, gp = run_python(params, x, False)
    d = (g[:, 0] - gp.mean(axis=1)) if kind == "cpp" else (g - gp)
    return {"gr_rms": float(np.sqrt(np.mean(d * d))), "gr_max": float(np.max(np.abs(d))),
            "out_db": rel_db(y - yp, yp)}


def rel_db(d: np.ndarray, ref: np.ndarray) -> float:
    return float(20.0 * np.log10(max(np.sqrt(np.mean(d * d)), 1e-30) / max(np.sqrt(np.mean(ref * ref)), 1e-30)))


def base_model() -> CompressorParams:
    """A feedforward model with a measured curve and a sidechain HPF (bus_auto), so the exact
    reference (key = input) is the same signal the C++ core detects."""
    d = json.loads(next(iter(sorted((REPO / "validation_runs").glob("bus_auto/analysis/model.json"))))
                   .read_text(encoding="utf-8"))
    p = CompressorParams.from_dict(d)
    return dataclasses.replace(p, topology="feedforward", sidechain_source="input", input_gain_db=0.0,
                               hysteresis_db=0.0, gr_dist_enabled=False, mix=1.0, output_stage="none",
                               stereo_link="max")


# Coefficients of the distortion cases: c2 = k2a*G + k2b*G^2, c3 = k3a*G + k3b*G^2 (G in dB).
GD = dict(gr_dist_k2=[2.0e-3, 1.0e-4], gr_dist_k3=[-4.0e-3, 2.0e-4])


def cases(base: CompressorParams) -> list[tuple[str, CompressorParams, dict]]:
    R = dataclasses.replace
    out = [("hysteresis 1.5 dB (max link)", R(base, hysteresis_db=1.5), {}),
           ("hysteresis 4 dB (independent)", R(base, hysteresis_db=4.0, stereo_link="independent"), {}),
           ("GR distortion off (coefficients set)", R(base, **GD, gr_dist_enabled=False), {}),
           ("GR distortion on", R(base, **GD, gr_dist_enabled=True), {}),
           ("GR distortion on + hysteresis", R(base, **GD, gr_dist_enabled=True, hysteresis_db=1.5), {}),
           ("GR distortion toggled on by the node", R(base, **GD, gr_dist_enabled=False), {"grdist": True})]
    for link in ("max", "mean", "sum", "independent"):
        out.append((f"stereo link {link}", R(base, stereo_link=link), {}))
    # the link chosen through the node parameter instead of the model
    out.append(("stereo link sum via node parameter", R(base, stereo_link="max"), {"link": "sum"}))
    return out


def run(seconds: float, only: str = "") -> list[dict]:
    x = stereo_probe(seconds)
    OUT.mkdir(parents=True, exist_ok=True)
    import soundfile as sf
    rows = []
    plain: dict[str, np.ndarray] = {}    # exact render of the plain model per link (effect column)
    for name, p, opt in cases(base_model()):
        if only not in name:
            continue
        gd = opt.get("grdist")
        link = opt.get("link")
        # Python applies a link override by replacing the model's link, GR distortion override by toggle
        pp = dataclasses.replace(p, stereo_link=link) if link else p
        yc, gc = run_cpp(p, x, link=NODE_LINK[link] if link else None,
                         grdist=(1 if gd else None))
        row = {"name": name}
        for kind, exact in (("exact", True), ("lut", False)):
            yp, gp = run_python(pp, x, exact, grdist=gd)
            d = gc - gp
            row[f"gr_rms_{kind}"] = float(np.sqrt(np.mean(d * d)))
            row[f"gr_max_{kind}"] = float(np.max(np.abs(d)))
            row[f"out_db_{kind}"] = rel_db(yc - yp, yp)
            if kind == "exact":
                if pp.stereo_link not in plain:
                    plain[pp.stereo_link] = run_python(dataclasses.replace(
                        pp, hysteresis_db=0.0, gr_dist_enabled=False), x, True)[0]
                row["effect_db"] = rel_db(yp - plain[pp.stereo_link], plain[pp.stereo_link])
                row["max_gr"] = float(np.max(gp))
                row["gr_diff_lr"] = float(np.sqrt(np.mean((gp[:, 0] - gp[:, 1]) ** 2)))
                tag = "".join(ch if ch.isalnum() else "_" for ch in name)[:40]
                sf.write(str(OUT / f"{tag}_python.wav"), yp.astype(np.float32), SR, subtype="FLOAT")
                sf.write(str(OUT / f"{tag}_cpp.wav"), yc.astype(np.float32), SR, subtype="FLOAT")
        row["ok"] = (row["gr_rms_exact"] <= GR_TOL and row["gr_rms_lut"] <= GR_TOL
                     and row["out_db_exact"] <= OUT_TOL)
        rows.append(row)
    return rows


def print_table(rows: list[dict]) -> None:
    hdr = (f"{'case':42s} {'maxGR':>6s} {'|GR L-R|':>8s} {'GR rms exact':>12s} {'GR rms lut':>10s} "
           f"{'out dB exact':>12s} {'out dB lut':>10s} {'effect dB':>9s}  result")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['name']:42s} {r['max_gr']:6.1f} {r['gr_diff_lr']:8.2f} {r['gr_rms_exact']:12.2e} "
              f"{r['gr_rms_lut']:10.2e} {r['out_db_exact']:12.1f} {r['out_db_lut']:10.1f} {r['effect_db']:9.1f}  "
              f"{'PASS' if r['ok'] else 'FAIL'}")
    sys.stdout.flush()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("-k", default="", help="only cases whose name contains this")
    args = ap.parse_args()
    rp.build_driver(force=True)
    rows = run(args.seconds, args.k)
    print()
    print_table(rows)
    bad = sum(0 if r["ok"] else 1 for r in rows)
    print(f"\n{len(rows) - bad}/{len(rows)} passed (GR rms <= {GR_TOL} dB, output rms diff <= {OUT_TOL} dB re output)")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
