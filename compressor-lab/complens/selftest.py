"""Synthetic end-to-end self test.

This does not prove that a real analogue unit is modelled correctly. It proves
that the measurement, fitting and export pipeline recovers a known compressor.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .analysis import analyze_capture
from .audio import write_wav
from .export import write_hise_export
from .model import CompressorParams, UniversalCompressor
from .report import write_report
from .signals import ProbeConfig, build_probe

QUICK = ProbeConfig(
    static_levels_db=(-48, -42, -36, -30, -24, -20, -16, -12, -8, -4, 0),
    knee_levels_db=(-32, -30, -28, -26, -24, -22, -20, -18, -16, -14, -12, -10, -8),
    static_step_s=0.55,
    static_gap_s=0.12,
    knee_step_s=0.28,
    knee_gap_s=0.08,
    sc_freqs_hz=(80, 250, 1000, 4000, 12000),
    release_tail_s=1.5,
    burst_gap_s=0.45,
    include_hysteresis_sweep=False,
    include_program_noise=False,
)


def _within(got: float, want: float, tol: float) -> bool:
    return abs(float(got) - float(want)) <= tol


def run_selftest(out_dir: Path, quick: bool = False) -> int:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = QUICK if quick else ProbeConfig()
    scenarios = [
        ("ff_peak_soft", CompressorParams(
            topology="feedforward", detector="peak", threshold_db=-24.0,
            ratio=4.0, knee_db=6.0, attack_ms=5.0, release_ms=120.0,
            makeup_db=0.0, sidechain_filters=[],
        )),
        ("fb_rms_hpf", CompressorParams(
            topology="feedback", detector="rms", threshold_db=-20.0,
            ratio=3.0, knee_db=0.0, attack_ms=12.0, release_ms=250.0,
            makeup_db=0.0,
            sidechain_filters=[{"kind": "highpass", "freq_hz": 120.0, "q": 0.707, "gain_db": 0.0}],
        )),
    ]
    results = []
    for i, (name, p) in enumerate(scenarios):
        print(f"[{i+1}/{len(scenarios)}] {name}")
        # Route each scenario to its own directory by temporarily changing cwd
        # is not desirable; build the files with a scenario suffix instead.
        x, manifest = build_probe(cfg)
        model = UniversalCompressor(p, cfg.sample_rate, cfg.channels)
        y, _ = model.process(x)
        d = out_dir / name
        d.mkdir(parents=True, exist_ok=True)
        write_wav(d / "probe.wav", x, cfg.sample_rate)
        (d / "probe.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        write_wav(d / "processed.wav", y, cfg.sample_rate)
        r = analyze_capture(d / "probe.wav", d / "processed.wav",
                            d / "probe.json", validate=True)
        r["scenario"] = name
        r["truth"] = p.to_dict()
        write_report(r, d / "report.html")
        (d / "analysis.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
        (d / "model.json").write_text(json.dumps(r["model"], indent=2), encoding="utf-8")
        write_hise_export(p, d / "hise")
        s = r["summary"]
        print(f"  recovered topology={s['topology']} detector={s['detector']} "
              f"T={s['threshold_db']:.2f} R={s['ratio']:.2f} "
              f"knee={s['knee_db']:.1f} attack={s['attack_ms']:.1f} "
              f"release={s['release_ms']:.1f}")
        print(f"  validation={r['validation']}")
        results.append(r)

    checks = []
    for r in results:
        t = CompressorParams.from_dict(r["truth"])
        s = r["summary"]
        checks.append((f"{r['scenario']} topology", s["topology"] == t.topology))
        checks.append((f"{r['scenario']} detector", s["detector"] == t.detector))
        checks.append((f"{r['scenario']} threshold", _within(s["threshold_db"], t.threshold_db, 2.0)))
        checks.append((f"{r['scenario']} ratio", _within(s["ratio"], t.ratio, 1.0)))
        # The summary attack is the 10-90 % time; the model parameter is the
        # first-order time constant, so compare against 2.2 * tau.
        checks.append((f"{r['scenario']} attack",
                       _within(s["attack_ms"], 2.2 * t.attack_ms, max(6.0, t.attack_ms * 0.9))))
        checks.append((f"{r['scenario']} release",
                       _within(s["release_ms"], t.release_ms, max(70.0, t.release_ms * 0.6))))
        v = r.get("validation", {})
        if v.get("available"):
            checks.append((f"{r['scenario']} validation correlation", v["output_correlation"] > 0.9))

    (out_dir / "selftest.json").write_text(json.dumps({
        "checks": [{"name": n, "ok": bool(ok)} for n, ok in checks],
        "results": results,
    }, indent=2), encoding="utf-8")
    failed = [n for n, ok in checks if not ok]
    print(f"checks: {len(checks) - len(failed)}/{len(checks)} passed")
    if failed:
        print("FAILED: " + ", ".join(failed))
        return 1
    print(f"self test passed; report at {out_dir}")
    return 0
