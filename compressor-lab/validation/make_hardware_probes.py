"""Generate the hardware probes for the LA-2A and SSL bus session plan.

Run from the compressor-lab directory:

    python validation/make_hardware_probes.py
    python validation/make_hardware_probes.py --out ../validation_runs/hardware

This writes the probe WAVs, manifests, and a capture_plan.json with the
settings for each capture. Each probe starts and ends with alignment clicks
(complens/markers.py; --no-markers for the plain probes). It does not contact
Access Analog or any other service.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from complens.signals import ProbeConfig, write_probe

LA2A = ProbeConfig(
    sample_rate=48000,
    channels=1,
    static_levels_db=(-48.0, -40.0, -32.0, -24.0, -16.0, -8.0, -4.0),
    static_step_s=8.0,
    static_gap_s=2.0,
    knee_levels_db=(-32.0, -30.0, -28.0, -26.0, -24.0, -22.0,
                    -20.0, -18.0, -16.0, -14.0, -12.0),
    knee_step_s=2.0,
    knee_gap_s=1.0,
    high_level_db=-12.0,
    low_level_db=-30.0,
    release_tail_s=12.0,
    burst_gap_s=1.5,
    sc_freqs_hz=(40.0, 160.0, 630.0, 2500.0, 10000.0),
    dist_levels_db=(-48.0, -36.0, -24.0, -12.0, -4.0),
    include_hysteresis_sweep=True,
    include_program_noise=True,
)

# Sine RMS levels stop at -4 dBFS (peak about -1 dBFS): a 0 dBFS RMS sine peaks
# at +3 dBFS and clips the float file at full scale on most players.

SSL_BUS = ProbeConfig(
    sample_rate=48000,
    channels=2,
    static_levels_db=(-48.0, -44.0, -40.0, -36.0, -32.0, -28.0, -24.0,
                      -20.0, -16.0, -12.0, -8.0, -4.0),
    static_step_s=3.0,
    static_gap_s=1.0,
    knee_levels_db=(-28.0, -26.0, -24.0, -22.0, -20.0,
                    -18.0, -16.0, -14.0, -12.0, -10.0),
    knee_step_s=1.5,
    knee_gap_s=0.5,
    high_level_db=-12.0,
    low_level_db=-30.0,
    release_tail_s=8.0,
    burst_gap_s=1.5,
    sc_freqs_hz=(40.0, 160.0, 630.0, 2500.0, 10000.0),
    dist_levels_db=(-48.0, -36.0, -24.0, -12.0, -4.0),
    include_hysteresis_sweep=False,
    include_program_noise=True,
)

CAPTURE_PLAN = {
    "la2a": {
        "unit": "Teletronix LA-2A style optical leveling amplifier (mono)",
        "probe": "la2a/probe.wav",
        "channels": 1,
        "fixed": {
            "gain": 30,
            "hf": 0,
            "note": "Keep Gain and HF fixed for the whole set. "
                    "Lower the chain input gain if C2 clips.",
        },
        "captures": [
            {"id": "c0_chain", "mode": "bypass", "peak_reduction": None,
             "purpose": "chain colour, latency, noise floor"},
            {"id": "c1_compress_pr50", "mode": "compress", "peak_reduction": 50,
             "purpose": "reference model"},
            {"id": "c2_compress_pr70", "mode": "compress", "peak_reduction": 70,
             "purpose": "high drive, gain law, limiting"},
            {"id": "c3_compress_pr30", "mode": "compress", "peak_reduction": 30,
             "purpose": "low drive, knee shape (optional)"},
            {"id": "c4_limit_pr50", "mode": "limit", "peak_reduction": 50,
             "purpose": "Compress/Limit difference"},
            {"id": "c5_repeat", "mode": "compress", "peak_reduction": 50,
             "purpose": "repeat C1, drift check (optional)"},
        ],
        "economical_subset": ["c0_chain", "c1_compress_pr50",
                              "c2_compress_pr70", "c4_limit_pr50"],
    },
    "ssl_bus": {
        "unit": "SSL G-series style VCA bus compressor (stereo)",
        "probe": "ssl_bus/probe.wav",
        "channels": 2,
        "fixed": {
            "makeup_db": 0,
            "sidechain_hpf_hz": None,
            "note": "Keep makeup and any sidechain-HPF switch fixed. "
                    "Use the unit's minimum threshold for C2 if -15 dB is not "
                    "available.",
        },
        "captures": [
            {"id": "c0_chain", "threshold_db": None, "ratio": None,
             "attack_ms": None, "release": None,
             "purpose": "chain colour, latency, noise floor"},
            {"id": "c1_ref_4to1_10ms_auto", "threshold_db": -10,
             "ratio": "4:1", "attack_ms": 10, "release": "auto",
             "purpose": "reference model"},
            {"id": "c2_high_drive", "threshold_db": -15,
             "ratio": "4:1", "attack_ms": 10, "release": "auto",
             "purpose": "high drive, knee, limiting"},
            {"id": "c3_ratio_10to1", "threshold_db": -10,
             "ratio": "10:1", "attack_ms": 10, "release": "auto",
             "purpose": "ratio extreme"},
            {"id": "c4_attack_fast", "threshold_db": -10,
             "ratio": "4:1", "attack_ms": 0.1, "release": "auto",
             "purpose": "attack extreme (optional)"},
            {"id": "c5_release_0p1", "threshold_db": -10,
             "ratio": "4:1", "attack_ms": 10, "release": "0.1 s",
             "purpose": "fixed release contrast to Auto"},
            {"id": "c6_repeat", "threshold_db": -10,
             "ratio": "4:1", "attack_ms": 10, "release": "auto",
             "purpose": "repeat C1, drift check (optional)"},
        ],
        "economical_subset": ["c0_chain", "c1_ref_4to1_10ms_auto",
                              "c2_high_drive", "c3_ratio_10to1",
                              "c5_release_0p1"],
    },
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT.parent / "validation_runs" / "hardware"))
    ap.add_argument("--no-markers", action="store_true",
                    help="omit the alignment clicks (default: probes carry them)")
    ap.add_argument("--plan-only", action="store_true",
                    help="write the capture plan but skip the WAV generation")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    markers = not args.no_markers

    for name, cfg in (("la2a", LA2A), ("ssl_bus", SSL_BUS)):
        d = out / name
        if args.plan_only:
            from complens.signals import build_probe
            audio, manifest = build_probe(cfg)
            if markers:
                from complens.markers import add_markers
                _, manifest = add_markers(audio, manifest, cfg.sample_rate)
            d.mkdir(parents=True, exist_ok=True)
            (d / "probe.json").write_text(json.dumps(manifest, indent=2),
                                          encoding="utf-8")
            duration = manifest["duration"]
        else:
            wav, manifest_path = write_probe(d, cfg, markers=markers)
            duration = json.loads(manifest_path.read_text(encoding="utf-8"))["duration"]
            print(f"wrote {wav}")
        print(f"  {name}: {duration:.1f} s, {cfg.channels} ch, {cfg.sample_rate} Hz")

    plan_path = out / "capture_plan.json"
    plan_path.write_text(json.dumps(CAPTURE_PLAN, indent=2), encoding="utf-8")
    print(f"wrote {plan_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
