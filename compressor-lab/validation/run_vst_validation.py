"""Render the validation VST3s through the probe and analyse the captures.

Run from the compressor-lab directory:
    python validation/run_vst_validation.py --force

The VST3 bundles live in ../../validationvsts. The script uses pedalboard.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT))

from complens.analysis import analyze_capture
from complens.audio import peak_db, read_wav, rms_db
from complens.export import write_hise_export
from complens.model import CompressorParams
from complens.plugin_host import render_vst3, write_capture
from complens.report import write_report

VST_ROOT = WORKSPACE / "validationvsts"
RUN_ROOT = WORKSPACE / "validation_runs"

LALA = VST_ROOT / "LALA.vst3"
FET = VST_ROOT / "FetSnap.vst3"
BUS = VST_ROOT / "BUSTERse.vst3"

CAPTURES = [
    {
        "id": "lala_medium",
        "plugin": LALA,
        "profile": "la2a",
        "settings": {"peak_reduction": 30, "gain": 20, "mg_db": 6, "hf": 100, "mode": 1},
        "params": {
            "peak_reduction": 30, "gain": 20, "mg_db": 6, "hf": 100,
            "mode": 1, "oversampling": "Oversampling Off", "bypass": False,
        },
    },
    {
        "id": "lala_heavy",
        "plugin": LALA,
        "profile": "la2a",
        "settings": {"peak_reduction": 60, "gain": 10, "mg_db": 6, "hf": 100, "mode": 1},
        "params": {
            "peak_reduction": 60, "gain": 10, "mg_db": 6, "hf": 100,
            "mode": 1, "oversampling": "Oversampling Off", "bypass": False,
        },
    },
    {
        "id": "fet_10",
        "plugin": FET,
        "profile": "fet",
        "settings": {"snap_db": 10, "output_db": -12, "tone": 50, "mix": 100},
        "params": {
            "snap_db": 10, "output_db": -12, "tone": 50, "mix": 100,
            "oversampling": "Oversampling Off", "bypass": False,
        },
    },
    {
        "id": "fet_20",
        "plugin": FET,
        "profile": "fet",
        "trim_db": -2.0,
        "settings": {"snap_db": 20, "output_db": -15, "tone": 50, "mix": 100,
                     "input_trim_db": -2.0},
        "params": {
            "snap_db": 20, "output_db": -15, "tone": 50, "mix": 100,
            "oversampling": "Oversampling Off", "bypass": False,
        },
    },
    {
        "id": "bus_auto",
        "plugin": BUS,
        "profile": "vca",
        "trim_db": -1.0,
        "settings": {"threshold_db": -6, "ratio": "4:1", "attack_time": 10,
                     "release_time": "Auto", "make_up_gain_db": 0.0,
                     "input_trim_db": -1.0},
        "params": {
            "threshold_db": -6, "ratio": "4:1", "attack_time": 10,
            "release_time": "Auto", "compressor_mix": 100,
            "make_up_gain_db": 0.0, "boost_db": 0, "hpf_hz": 20, "hf": 100,
            "mid_gain_db": 0, "transient_mix": 0, "xformer": 0, "turbo": 0,
            "oversampling": "Oversampling Off", "bypass": False,
        },
    },
    {
        "id": "bus_fast",
        "plugin": BUS,
        "profile": "vca",
        "trim_db": -1.0,
        "settings": {"threshold_db": -6, "ratio": "4:1", "attack_time": 10,
                     "release_time": ".1 sec", "make_up_gain_db": 0.0,
                     "input_trim_db": -1.0},
        "params": {
            "threshold_db": -6, "ratio": "4:1", "attack_time": 10,
            "release_time": ".1 sec", "compressor_mix": 100,
            "make_up_gain_db": 0.0, "boost_db": 0, "hpf_hz": 20, "hf": 100,
            "mid_gain_db": 0, "transient_mix": 0, "xformer": 0, "turbo": 0,
            "oversampling": "Oversampling Off", "bypass": False,
        },
    },
]


def _summary_row(cid: str, result: dict, plugin: str | None = None) -> dict:
    s = result["summary"]
    return {
        "capture": cid,
        "plugin": plugin or "",
        "settings": json.dumps(result.get("factory_settings", {}), separators=(",", ":")),
        "topology": s.get("topology"),
        "detector": s.get("detector"),
        "threshold_db": s.get("threshold_db"),
        "ratio": s.get("ratio"),
        "knee_db": s.get("knee_db"),
        "attack_ms": s.get("attack_ms"),
        "release_ms": s.get("release_ms"),
        "release_mode": s.get("release_mode"),
        "sidechain": s.get("sidechain_filter"),
        "stereo": s.get("stereo_link"),
        "output_stage": s.get("output_stage"),
        "auto_makeup": result.get("static", {}).get("best", {}).get("auto_makeup"),
        "release_memory_ms": s.get("release_memory_ms"),
        "release_auto_depth": s.get("release_auto_depth"),
        "validation_quality": result.get("validation", {}).get("quality"),
        "validation_corr": result.get("validation", {}).get("output_correlation"),
        "validation_gr_rmse": result.get("validation", {}).get("gr_rmse_db"),
        "validation_seconds": result.get("validation", {}).get("seconds"),
        "attack_rmse_db": result.get("validation", {}).get("segments", {}).get("attack", {}).get("gr_rmse_db"),
        "release_rmse_db": result.get("validation", {}).get("segments", {}).get("release", {}).get("gr_rmse_db"),
        "release_shape_rmse_db": result.get("validation", {}).get("segments", {}).get("release", {}).get("shape_rmse_db"),
        "program_rmse_db": result.get("validation", {}).get("segments", {}).get("program", {}).get("rmse_db"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", default=None,
                    help="probe directory (default: validation_runs/probe or probe_slow)")
    ap.add_argument("--out", default=str(RUN_ROOT))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--analyze-only", action="store_true",
                    help="re-analyse existing captures without re-rendering")
    ap.add_argument("--render-only", action="store_true",
                    help="render the captures and stop before analysis")
    ap.add_argument("--slow-static", action="store_true",
                    help="use the 6 s / 2 s slow static staircase")
    ap.add_argument("--no-validate", action="store_true")
    ap.add_argument("--validate-seconds", type=float, default=0.0,
                    help="validation excerpt length; 0 = full probe (default)")
    ap.add_argument("--fit-dynamics", action="store_true",
                    help="refine attack/release against the measured GR envelopes")
    args = ap.parse_args()

    probe_dir = Path(args.probe) if args.probe else RUN_ROOT / (
        "probe_slow" if args.slow_static else "probe")
    probe_path = probe_dir / "probe.wav"
    manifest = probe_dir / "probe.json"
    if not probe_path.exists():
        from complens.signals import ProbeConfig, write_probe
        print(f"generating {probe_dir}")
        write_probe(probe_dir, ProbeConfig(release_tail_s=10.0,
                                           include_program_noise=True,
                                           burst_gap_s=1.5,
                                           slow_static=args.slow_static))
    audio, sr = read_wav(probe_path)
    print(f"probe {probe_path} {audio.shape[0]/sr:.1f}s {sr}Hz")

    out_root = Path(args.out)
    rows = []
    for cap in CAPTURES:
        cid = cap["id"]
        out = out_root / cid
        existing = out / "analysis" / "analysis.json"
        if existing.exists() and not args.force and not args.analyze_only:
            print(f"skip {cid}")
            result = json.loads(existing.read_text())
        else:
            if not args.analyze_only:
                print(f"render {cid} ({cap['plugin'].name})")
                trim = float(cap.get("trim_db", 0.0))
                audio_in = audio * (10.0 ** (trim / 20.0))
                y, info = render_vst3(cap["plugin"], audio_in, sr, cap["params"])
                write_capture(out, audio_in, sr, y, info, cap["settings"])
                shutil.copy2(manifest, out / "probe.json")
                print(f"  out rms {rms_db(y[:,0]):.2f} dB, peak {peak_db(y[:,0]):.2f} dB")
                if args.render_only:
                    continue
            result = analyze_capture(out / "probe.wav", out / "processed.wav",
                                     out / "probe.json",
                                     validate=not args.no_validate,
                                     validate_seconds=args.validate_seconds,
                                     fit_dynamics=args.fit_dynamics)
            result["factory_settings"] = cap["settings"]
            (out / "analysis").mkdir(parents=True, exist_ok=True)
            (out / "analysis" / "analysis.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            (out / "analysis" / "model.json").write_text(
                json.dumps(result["model"], indent=2), encoding="utf-8")
            write_report(result, out / "analysis" / "report.html")
            p = CompressorParams.from_dict(result["model"])
            write_hise_export(p, out / "analysis" / "hise", profile=cap["profile"])
        rows.append(_summary_row(cid, result, cap["plugin"].name))

    if args.render_only:
        print("render-only: captures written, analysis skipped")
        return 0

    (out_root / "validation_summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    headers = list(rows[0].keys()) if rows else []
    lines = ["# VST3 validation", "",
             "| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(h, "")) for h in headers) + " |")
    (out_root / "validation_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out_root / 'validation_summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
