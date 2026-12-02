"""Generate the files for the SSL-style VCA knob-mapping hardware session.

Run from the compressor-lab directory:

    python validation/make_ssl_knob_session.py
    python validation/make_ssl_knob_session.py --out ../validation_runs/hardware/ssl_knobs

Needs the ssl_mono session (main probe, dynamics probe and the measured model):
validation_runs/hardware/ssl_mono (--src, --model to change).

Writes one folder per knob setting; each is a session dir for
`complens split-session <take> --session-dir <folder>` with the take at
<folder>/session_take.wav:

    rel_0.1 rel_0.3 rel_0.6 rel_1.2   01_main/  probe.wav probe.json settings.json
                                      (attack 1 ms, release 0.1 / 0.3 / 0.6 / 1.2 s)
    atk_0.1 atk_0.3 atk_1 atk_3 atk_10 atk_30
                                      01_attack/ probe.wav probe.json settings.json
                                      (attack knob in ms, release 0.1 s)
    xcheck_a30_r0.6                   01_main/  (attack 30 ms, release 0.6 s)
    dyn_r1.2                          02_dynamics/ (optional, attack 1 ms, release 1.2 s)
    dist_in dist_out                  01_distortion/ probe.wav probe.json settings.json
                                      (attack 1 ms, release 1.2 s; COMPRESSOR in / out)
    SESSION.md                        playback order (copy of docs/SSL_KNOB_SESSION.md)

The attack and distortion probe levels come from the measured model's static curve.
WAVs are gitignored. With --only-distortion only dist_in, dist_out and SESSION.md
are written (the other folders are left untouched).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from complens.attack_probe import AttackConfig, write_attack_probe  # noqa: E402
from complens.distortion_probe import DistortionConfig, write_distortion_probe  # noqa: E402
from complens.model import load_params  # noqa: E402

PANEL = {"threshold": -15, "ratio": 4, "makeup_db": 0}
RELEASES = (0.1, 0.3, 0.6, 1.2)
ATTACKS = (0.1, 0.3, 1, 3, 10, 30)


def settings(attack_ms: float, release_s: float, note: str, compressor: str = "in") -> dict:
    return {
        "unit": "Audioscape Comp (SSL-style VCA bus compressor), mono capture",
        "threshold": PANEL["threshold"], "ratio": PANEL["ratio"],
        "attack_ms": attack_ms, "release": f"{release_s:g} s",
        "release_ms": release_s * 1000.0, "makeup_db": PANEL["makeup_db"],
        "compressor": compressor,
        "notes": note,
    }


def put(dst: Path, files: dict[str, Path], sett: dict) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for name, src in files.items():
        if (dst / name).resolve() != Path(src).resolve():
            shutil.copy2(src, dst / name)
    (dst / "settings.json").write_text(json.dumps(sett, indent=2), encoding="utf-8")


def main() -> int:
    hw = ROOT.parent / "validation_runs" / "hardware"
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(hw / "ssl_knobs"))
    ap.add_argument("--src", default=str(hw / "ssl_mono"))
    ap.add_argument("--model", default=None,
                    help="measured model.json (default <src>/01_main/analysis/model.json)")
    ap.add_argument("--carrier-hz", type=float, default=4000.0,
                    help="attack probe carrier (default 4000: resolves rises down to about 0.2 ms; 1000 floors at about 0.5 ms)")
    ap.add_argument("--only-distortion", action="store_true",
                    help="write only dist_in, dist_out and SESSION.md (keep the other folders as they are)")
    ap.add_argument("--no-markers", action="store_true", help="omit the alignment clicks")
    args = ap.parse_args()
    out, src = Path(args.out), Path(args.src)
    model_path = Path(args.model) if args.model else src / "01_main" / "analysis" / "model.json"
    main_files = {"probe.wav": src / "01_main" / "probe.wav",
                  "probe.json": src / "01_main" / "probe.json"}
    dyn_files = {"probe.wav": src / "02_dynamics" / "probe.wav",
                 "dynamics.json": src / "02_dynamics" / "dynamics.json"}
    for f in [*main_files.values(), *dyn_files.values(), model_path]:
        if not f.exists():
            print(f"error: missing {f}", file=sys.stderr)
            return 2
    params = load_params(model_path)
    out.mkdir(parents=True, exist_ok=True)

    markers = not args.no_markers
    dwav, djs, dman = write_distortion_probe(out / "dist_in" / "01_distortion", params,
                                             DistortionConfig(), markers=markers)
    dist_files = {"probe.wav": dwav, "probe.json": djs}
    dist_s = dman["duration"]
    main_s = json.loads(main_files["probe.json"].read_text())["duration"]
    dyn_s = json.loads(dyn_files["dynamics.json"].read_text())["duration"]
    note = "distortion probe, attack 1 ms, release 1.2 s, COMPRESSOR "
    put(out / "dist_in" / "01_distortion", dist_files,
        settings(1, 1.2, note + "in", compressor="in"))
    put(out / "dist_out" / "01_distortion", dist_files,
        settings(1, 1.2, note + "out (bypass reference; the only change from dist_in)", compressor="out"))

    if args.only_distortion:
        atk_s = json.loads((out / "atk_0.1" / "01_attack" / "probe.json").read_text())["duration"]
        man = json.loads((out / "atk_0.1" / "01_attack" / "probe.json").read_text())
    else:
        cfg = AttackConfig(carrier_hz=args.carrier_hz)
        wav, js, man = write_attack_probe(out / "atk_0.1" / "01_attack", params, cfg,
                                          markers=markers)
        atk_files = {"probe.wav": wav, "probe.json": js}
        atk_s = man["duration"]
        for r in RELEASES:
            put(out / f"rel_{r:g}" / "01_main", main_files, settings(1, r, "release sweep, attack 1 ms"))
        for a in ATTACKS:
            d = out / f"atk_{a:g}" / "01_attack"
            put(d, atk_files, settings(a, 0.1, "attack sweep, release 0.1 s"))
        put(out / "xcheck_a30_r0.6" / "01_main", main_files,
            settings(30, 0.6, "cross-check, attack 30 ms, release 0.6 s"))
        put(out / "dyn_r1.2" / "02_dynamics", dyn_files,
            settings(1, 1.2, "optional: release memory check at release 1.2 s"))
    sheet = ROOT / "docs" / "SSL_KNOB_SESSION.md"
    if sheet.exists():
        shutil.copy2(sheet, out / "SESSION.md")

    plan = man["plan"]
    print(f"wrote {out}")
    print(f"  bed {plan['bed_db']:.2f} dBFS; " + "; ".join(
        f"{l['depth_db']:g} dB GR at {l['level_db']:.2f} dBFS (predicted {l['predicted_gr_db']:.2f})"
        for l in plan["levels"]))
    print(f"  attack probe {atk_s:.1f} s, main probe {main_s:.1f} s, dynamics probe {dyn_s:.1f} s, "
          f"distortion probe {dist_s:.1f} s")
    n_main, n_atk = len(RELEASES) + 1, len(ATTACKS)
    total = n_main * main_s + n_atk * atk_s + 2 * dist_s
    print(f"  playback: {n_main} x main + {n_atk} x attack + 2 x distortion = {total:.0f} s "
          f"({total / 60:.1f} min); with dynamics {(total + dyn_s) / 60:.1f} min")
    for c in dman["plan"]["carriers"]:
        st = c["steps"]
        print(f"  distortion {c['freq_hz']:g} Hz: {len(st)} steps, threshold level "
              f"{c['threshold_level_db']:.2f} dBFS, {st[0]['level_db']:.2f} ... {st[-1]['level_db']:.2f} dBFS, "
              f"GR 0 ... {st[-1]['predicted_gr_db']:.1f} dB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
