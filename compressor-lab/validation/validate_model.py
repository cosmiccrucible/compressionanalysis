"""Re-validate fitted models against captures, over the full probe.

Run from the compressor-lab directory:

    python validation/validate_model.py
    python validation/validate_model.py --seconds 60
    python validation/validate_model.py --capture bus_auto --seconds 0

The normal analyser validates the first 60 s by default, which covers the
static staircase, knee scan, crest tests and attack bursts. This script
re-runs validation over the whole probe (release tails, sidechain, programme
noise) and reports the per-segment numbers side by side. It writes
``validation_runs/validation_report.md`` and a ``validation_full.json`` next
to each capture's analysis.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT))

from complens.analysis import revalidate_analysis
from complens.audio import read_wav


def _num(v, digits: int = 3) -> str:
    if v is None:
        return "-"
    try:
        return f"{float(v):.{digits}f}"
    except (TypeError, ValueError):
        return "-"


def _captures(root: Path, only: str | None) -> list[Path]:
    out = []
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        if only and d.name != only:
            continue
        if (d / "analysis" / "analysis.json").exists() and (d / "probe.wav").exists() \
                and (d / "processed.wav").exists():
            out.append(d)
    return out


def _row(name: str, v: dict) -> dict:
    seg = v.get("segments", {})
    atk = seg.get("attack", {})
    rel = seg.get("release", {})
    prog = seg.get("program", {})
    return {
        "capture": name,
        "seconds": _num(v.get("seconds"), 1),
        "corr": _num(v.get("output_correlation"), 5),
        "out_rmse": _num(v.get("output_rmse"), 5),
        "gr_rmse_db": _num(v.get("gr_rmse_db")),
        "gr_max_db": _num(v.get("gr_max_error_db")),
        "attack_rmse_db": _num(atk.get("gr_rmse_db")),
        "attack_corr": _num(atk.get("corr"), 4),
        "release_rmse_db": _num(rel.get("gr_rmse_db")),
        "release_shape_rmse_db": _num(rel.get("shape_rmse_db")),
        "release_corr": _num(rel.get("corr"), 4),
        "program_rmse_db": _num(prog.get("rmse_db")),
        "quality": v.get("quality", "-"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(WORKSPACE / "validation_runs"))
    ap.add_argument("--capture", default=None)
    ap.add_argument("--seconds", type=float, default=0.0,
                    help="validation excerpt length; 0 means the full probe")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(args.root)
    caps = _captures(root, args.capture)
    if not caps:
        print(f"no complete captures under {root}")
        return 1
    rows = []
    for cap_dir in caps:
        analysis = json.loads((cap_dir / "analysis" / "analysis.json").read_text(encoding="utf-8"))
        probe = cap_dir / "probe.wav"
        processed = cap_dir / "processed.wav"
        manifest = cap_dir / "probe.json"
        x, sr = read_wav(probe)
        y, sr2 = read_wav(processed)
        if sr != sr2:
            print(f"  sample rate mismatch: {sr} vs {sr2}")
            continue
        n = min(len(x), len(y))
        print(f"validate {cap_dir.name}: {n / sr:.1f}s at {sr} Hz")
        v = revalidate_analysis(analysis, probe, processed, manifest,
                                max_seconds=args.seconds)
        (cap_dir / "analysis" / "validation_full.json").write_text(
            json.dumps(v, indent=2), encoding="utf-8")
        rows.append(_row(cap_dir.name, v))
        print(f"  corr {v.get('output_correlation')} GR RMSE {v.get('gr_rmse_db')} "
              f"quality {v.get('quality')}")

    headers = list(rows[0].keys())
    lines = ["# Full-probe model validation", "",
             f"Validation excerpt: {'full probe' if args.seconds <= 0 else f'{args.seconds:g} s'}",
             "",
             "| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(r[h]) for h in headers) + " |")
    text = "\n".join(lines) + "\n"
    out = Path(args.out) if args.out else root / "validation_report.md"
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
