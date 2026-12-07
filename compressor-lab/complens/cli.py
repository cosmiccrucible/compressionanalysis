"""Command line interface."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import __version__
from .analysis import analyze_capture, save_analysis, model_from_analysis
from .audio import read_wav, write_wav
from .export import write_hise_export
from .model import CompressorParams, UniversalCompressor, load_params, save_params
from .node_format import write_node_json
from .profiles import profile_names
from .report import write_report
from .dynamics import analyze_dynamics, save_dynamics
from .dynamics_probe import DynamicsConfig, load_model as load_dynamics_model, write_dynamics_probe
from .signals import ProbeConfig, write_probe


def _print_markers(m: dict) -> None:
    if not m.get("found"):
        print("  markers      : not found")
        return
    print(f"  markers      : latency {m['latency_start_samples']:.2f} samples start, "
          f"{m['latency_end_samples']:.2f} end; drift {m['drift_ppm']:+.2f} ppm "
          f"({m['drift_end_samples']:+.2f} samples over the file); confidence {m['confidence']:.2f}")


def _print_summary(result: dict) -> None:
    s = result["summary"]
    print(f"  topology     : {s['topology']} (static fit only; the wizard decides at finalize)")
    print(f"  detector     : {s['detector']}")
    print(f"  threshold    : {s['threshold_db']:.2f} dB ({result['static']['domain']})")
    eff = s.get("ratio_effective")
    if eff is not None and s.get("topology") == "feedback":
        print(f"  ratio        : {eff:.2f} : 1 input to output (gain computer in the loop {s['ratio']:.2f} : 1)")
    else:
        print(f"  ratio        : {eff if eff is not None else s['ratio']:.2f} : 1")
    print(f"  knee         : {s['knee_db']:.2f} dB")
    print(f"  attack       : {s['attack_ms']:.2f} ms")
    print(f"  release      : {s['release_ms']:.2f} ms ({s['release_mode']})")
    print(f"  sidechain    : {s['sidechain_filter']}")
    print(f"  stereo       : {s['stereo_link']}")
    if result.get("validation", {}).get("available"):
        v = result["validation"]
        print(f"  validation   : corr {v['output_correlation']:.4f}, "
              f"GR RMSE {v.get('gr_rmse_db')} dB")
    if result.get("markers"):
        _print_markers(result["markers"])
        for w in result["markers"]["warnings"]:
            print(f"warning: {w}")


def cmd_probe(args: argparse.Namespace) -> int:
    cfg = ProbeConfig(sample_rate=args.sr, channels=args.channels)
    if args.quick:
        cfg.static_step_s = 0.55
        cfg.static_gap_s = 0.12
        cfg.knee_step_s = 0.28
        cfg.knee_gap_s = 0.08
        cfg.release_tail_s = 1.2
        cfg.burst_gap_s = 0.5
        cfg.include_hysteresis_sweep = False
        cfg.include_program_noise = False
    if args.long_release:
        # Optical and vari-mu units can have a slow release tail of 10 s or
        # more. The extra time is deliberate; do not use --quick with this.
        cfg.release_tail_s = max(cfg.release_tail_s, 15.0)
        cfg.include_program_noise = True
        cfg.burst_gap_s = max(cfg.burst_gap_s, 2.0)
    if args.slow_static:
        if args.quick:
            print("warning: --slow-static overrides --quick step lengths")
        cfg.apply_slow_static()
    wav, manifest = write_probe(args.out, cfg, bit_depth=args.bit_depth, markers=args.markers)
    print(f"wrote {wav}")
    print(f"wrote {manifest}")
    print(f"duration {json.loads(manifest.read_text())['duration']:.1f} s, "
          f"{cfg.sample_rate} Hz, {cfg.channels} ch")
    print("Render probe.wav through the compressor at the same sample rate, "
          "then run: complens analyze probe.wav processed.wav")
    return 0


def cmd_probe_dynamics(args: argparse.Namespace) -> int:
    kw = dict(sample_rate=args.sr, channels=args.channels, seed=args.seed,
              pilot_db=args.pilot_db, rest_s=args.rest, ref_tail_s=args.ref_tail,
              tail_s=max(15.0, args.tail), model_path=args.model)
    cfg = DynamicsConfig.reduced_preset(**kw) if args.quick else DynamicsConfig.full(**kw)
    params = load_dynamics_model(args.model) if args.model else None
    try:
        wav, manifest_path, manifest = write_dynamics_probe(args.out, cfg, params,
                                                            bit_depth=args.bit_depth,
                                                            markers=args.markers)
    except ValueError as exc:
        print(f"error: {exc}")
        return 2
    print(f"wrote {wav}")
    print(f"wrote {manifest_path}")
    print(f"mode {manifest['mode']}: duration {manifest['duration']:.1f} s "
          f"({manifest['duration'] / 60.0:.1f} min), {cfg.sample_rate} Hz, {cfg.channels} ch, "
          f"{len(manifest['segments'])} segments")
    for row in manifest["levels"]:
        ach = row["depth_achieved_db"]
        print(f"  depth {row['nominal_depth_db']:g} dB -> input {row['level_db']:.2f} dBFS RMS"
              + (f" (achieved {ach:.2f} dB)" if ach is not None else " (depth unknown, fixed level)"))
    for w in manifest["warnings"]:
        print(f"warning: {w}")
    print("Render probe.wav through the compressor at the same sample rate, then run: "
          "complens analyze-dynamics probe.wav processed.wav --out DIR")
    return 0


def cmd_analyze_dynamics(args: argparse.Namespace) -> int:
    try:
        result = analyze_dynamics(args.probe, args.processed, args.manifest, g0_mode=args.g0_mode,
                                  channel=args.channel)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    manifest_path = args.manifest or Path(args.probe).with_name("dynamics.json")
    out = args.out or str(Path(args.processed).parent / "dynamics_analysis")
    jp, rp = save_dynamics(result, out, manifest_path)
    print(f"wrote {jp}")
    print(f"wrote {rp}")
    for w in result["warnings"]:
        print(f"warning: {w}")
    if result.get("markers"):
        _print_markers(result["markers"])
    fp = result["fingerprints"]
    print(f"cells {len(result['cells'])}; incomplete recovery: "
          f"{len(fp['incomplete_recovery'])}; cells not starting from rest: {len(fp['memory_flags'])}")
    return 0


def _load_model_arg(path: str) -> CompressorParams:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("kind") == "complens_analysis":
        return model_from_analysis(data)
    if "model" in data:
        return CompressorParams.from_dict(data["model"])
    return CompressorParams.from_dict(data)


def cmd_check_markers(args: argparse.Namespace) -> int:
    from .markers import find_markers
    try:
        _, sr = read_wav(args.probe)
        rec, sr2 = read_wav(args.recorded)
        if sr != sr2:
            print(f"error: sample rate mismatch: probe {sr} Hz, recorded {sr2} Hz", file=sys.stderr)
            return 2
        manifest_path = args.manifest
        if manifest_path is None:
            probe_dir = Path(args.probe).parent
            for name in ("probe.json", "dynamics.json", "calibration.json"):
                if (probe_dir / name).exists() and "markers" in json.loads(
                        (probe_dir / name).read_text(encoding="utf-8")):
                    manifest_path = probe_dir / name
                    break
            if manifest_path is None:
                manifest_path = Path(args.probe).with_suffix(".json")
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        m = find_markers(rec, manifest, sr, channel=args.channel)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"manifest {manifest_path}")
    if m["start"]:
        print(f"  start clicks at {m['start']['positions'][0]:.2f}, {m['start']['positions'][1]:.2f} "
              f"(expected {m['start']['expected'][0]}, {m['start']['expected'][1]}); "
              f"NCC {m['start']['ncc'][0]:.2f}, {m['start']['ncc'][1]:.2f}")
    if m["end"]:
        print(f"  end clicks at {m['end']['positions'][0]:.2f}, {m['end']['positions'][1]:.2f} "
              f"(expected {m['end']['expected'][0]}, {m['end']['expected'][1]}); "
              f"NCC {m['end']['ncc'][0]:.2f}, {m['end']['ncc'][1]:.2f}")
    if m["latency_start_samples"] is not None:
        print(f"  latency start: {m['latency_start_samples']:.2f} samples "
              f"({m['latency_start_ms']:.3f} ms)")
    if m["latency_end_samples"] is not None:
        print(f"  latency end  : {m['latency_end_samples']:.2f} samples "
              f"({m['latency_end_ms']:.3f} ms)")
    if m["drift_ppm"] is not None:
        print(f"  drift        : {m['drift_ppm']:+.2f} ppm "
              f"({m['drift_end_samples']:+.2f} samples over the file)")
    print(f"  confidence   : {m['confidence']:.2f}")
    for w in m["warnings"]:
        print(f"warning: {w}")
    if args.out:
        Path(args.out).write_text(json.dumps(m, indent=2), encoding="utf-8")
    if not m["found"]:
        print("error: markers missing", file=sys.stderr)
        return 1
    return 0


def _wav_bit_depth(path) -> int:
    """Bit depth to write for a cut: the input's PCM depth (16/24), else 32 float."""
    with open(path, "rb") as fh:
        head = fh.read(4096)
    i = head.find(b"fmt ")
    if i >= 0 and len(head) >= i + 24:
        tag = int.from_bytes(head[i + 8:i + 10], "little")
        bits = int.from_bytes(head[i + 22:i + 24], "little")
        if tag == 1 and bits in (16, 24):
            return bits
    return 32


def _default_manifest(probe: Path) -> Path:
    for name in ("probe.json", "dynamics.json", "calibration.json"):
        f = probe.parent / name
        if f.exists() and "markers" in json.loads(f.read_text(encoding="utf-8")):
            return f
    return probe.with_suffix(".json")


def _session_entries(session_dir: Path) -> list[tuple[str, Path, Path]]:
    found = []
    for sub, wav, man in (("00_calibration", "calibration.wav", "calibration.json"),
                          ("01_main", "probe.wav", "probe.json"),
                          ("01_attack", "probe.wav", "probe.json"),
                          ("01_distortion", "probe.wav", "probe.json"),
                          ("02_dynamics", "probe.wav", "dynamics.json")):
        if (session_dir / sub / wav).exists() and (session_dir / sub / man).exists():
            found.append((sub, session_dir / sub / wav, session_dir / sub / man))
    return found


def cmd_split_session(args: argparse.Namespace) -> int:
    from .markers import cut_take, split_session
    try:
        entries: list[tuple[str, Path, Path]] = []
        if args.session_dir:
            sdir = Path(args.session_dir)
            entries = _session_entries(sdir)
            out_root = sdir
            if not entries:
                print(f"error: no probe files found in {sdir}", file=sys.stderr)
                return 2
        else:
            if not args.probe or not args.out_dir:
                print("error: give --session-dir, or --probe (repeatable) with --out-dir",
                      file=sys.stderr)
                return 2
            out_root = Path(args.out_dir)
            for spec in args.probe:
                wav, _, man = spec.partition(",")
                wp = Path(wav)
                entries.append((wp.parent.name or wp.stem, wp, Path(man) if man else _default_manifest(wp)))
        names = [e[0] for e in entries]
        if len(set(names)) != len(names):
            print("error: probe files must have distinct names (their folder names)", file=sys.stderr)
            return 2
        take, sr = read_wav(args.take)
        manifests = []
        for name, wav, man in entries:
            pr, psr = read_wav(wav)
            if psr != sr:
                print(f"error: {name}: sample rate {psr} Hz differs from the take ({sr} Hz)",
                      file=sys.stderr)
                return 2
            manifests.append((name, json.loads(Path(man).read_text(encoding="utf-8")), pr.shape[0]))
        report = split_session(take, manifests, sr, channel=args.channel,
                               pre_s=args.pre, post_s=args.post)
        bits = _wav_bit_depth(args.take)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"take {args.take}: {take.shape[0] / sr:.1f} s, {take.shape[1]} ch, {sr} Hz")
    print(f"{'file':<16}{'start s':>10}{'latency':>12}{'end lat':>12}{'drift ppm':>11}"
          f"{'NCC s/e':>12}  cut")
    rc = 0
    for f in report["files"]:
        if not f["found"]:
            print(f"{f['name']:<16}NOT FOUND (no start pattern with a matching end pair)")
            rc = 1
            continue
        out = out_root / f["name"] / "recorded.wav"
        f["output"] = str(out)
        if out.exists() and not args.force:
            f["written"] = False
            note = "exists, skipped (--force to overwrite)"
            rc = 1
        else:
            out.parent.mkdir(parents=True, exist_ok=True)
            write_wav(out, cut_take(take, f), sr, bit_depth=bits)
            f["written"] = True
            note = str(out)
        print(f"{f['name']:<16}{f['start_click'] / sr:>10.3f}{f['latency_samples']:>12.2f}"
              f"{f['latency_end_samples']:>12.2f}{f['drift_ppm']:>+11.2f}"
              f"{f['start_ncc']:>7.2f}/{f['end_ncc']:.2f}  {note}")
    print(f"order in take: {', '.join(report['order']) or '(none)'}")
    for u in report["unexplained"]:
        print(f"warning: unexplained start pattern at {u['start_click'] / sr:.3f} s "
              f"(NCC {u['start_ncc']:.2f}): no probe file's end pair follows it")
    if report["unassigned"]:
        print("error: not found: " + ", ".join(report["unassigned"]), file=sys.stderr)
    out_root.mkdir(parents=True, exist_ok=True)
    rp = Path(args.report) if args.report else out_root / "split_report.json"
    rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {rp}")
    return rc


def cmd_analyze_attack(args: argparse.Namespace) -> int:
    from .attack_probe import analyze_attack, save_attack
    try:
        model = load_params(args.model) if args.model else None
        res = analyze_attack(args.probe, args.recorded, args.manifest, model,
                             ref_release_ms=args.ref_release_ms)
    except (ValueError, FileNotFoundError, StopIteration) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    jp, mp = save_attack(res, args.out)
    print(f"wrote {jp}")
    print(f"wrote {mp}")
    if res.get("markers"):
        _print_markers(res["markers"])
    for r in res["summary"]:
        print(f"  depth {r['depth_db']:g} dB: rise 10-90 {r.get('rise_ms')} ms, "
              f"tau {r.get('tau_ms')} ms, end GR {r.get('end_gr_db')} dB (n={r['n']})")
    for r in res["static"]:
        print(f"  static {r['tag']:<5} {r['direction']:<5} {r['level_db']:7.2f} dBFS: "
              f"GR {r.get('gr_db')} dB (predicted {r.get('predicted_gr_db')})")
    return 0


def cmd_analyze_distortion(args: argparse.Namespace) -> int:
    from .distortion_probe import analyze_distortion, save_distortion
    try:
        model = load_params(args.model) if args.model else None
        res = analyze_distortion(args.probe, args.recorded, args.manifest, args.bypass, model)
    except (ValueError, FileNotFoundError, StopIteration) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    jp, mp = save_distortion(res, args.out)
    print(f"wrote {jp}")
    print(f"wrote {mp}")
    if res.get("markers"):
        _print_markers(res["markers"])
    key = "m1_in" if args.bypass else "m2"
    for c in res["carriers"]:
        print(f"  {c['freq_hz']:g} Hz ({key}: GR-element THD dB, '<' = below floor)")
        for s in c["steps"]:
            m = s.get(key)
            if m is None:
                continue
            val = f"<{m['floor_db']:.0f}" if m.get("flagged") else f"{m['thd_db']:.1f}"
            print(f"    in {s['level_db']:7.2f} dBFS  GR {s['gr_db']:6.2f} dB  THD {s['thd_db']:7.1f}  "
                  f"GR-element {val}")
    return 0


def cmd_distortion_vs_release(args: argparse.Namespace) -> int:
    from .distortion_probe import distortion_vs_release, save_release
    try:
        res = distortion_vs_release(args.dirs, sub=args.sub)
    except (ValueError, FileNotFoundError, StopIteration, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    jp, mp = save_release(res, args.out)
    print(f"wrote {jp}")
    print(f"wrote {mp}")
    for r in res["runs"]:
        print(f"  {r['label']} (release {r['release_ms']} ms): " + ", ".join(
            f"{t['freq_hz']:g} Hz {t['thd_db']:.1f}" + ("" if t.get("above_floor", True) else "?")
            for t in r["tones"]))
    return 0


def _make_probe_report(man: dict, wav: Path, js: Path) -> None:
    print(f"wrote {wav}")
    print(f"wrote {js}")
    print(f"duration {man['duration']:.1f} s ({man['duration'] / 60.0:.1f} min), "
          f"{man['sample_rate']} Hz, {man['channels']} ch, peak {man.get('peak_dbfs', float('nan')):.1f} dBFS")
    for w in man.get("plan", {}).get("warnings", []):
        print(f"warning: {w}")


def cmd_make_probe(args: argparse.Namespace) -> int:
    """Revision 8 probes: hysteresis, detector, stereo-link (levels planned from a reference model)."""
    from . import detector_probe, hysteresis_probe, stereo_link_probe
    try:
        model = _load_model_arg(args.model)
        markers = not args.no_markers
        if args.kind == "hysteresis":
            cfg = hysteresis_probe.HysteresisConfig(sample_rate=args.sr)
            wav, js, man = hysteresis_probe.write_hysteresis_probe(
                args.out, model, cfg, markers=markers, bit_depth=args.bit_depth)
        elif args.kind == "detector":
            cfg = detector_probe.DetectorConfig(sample_rate=args.sr)
            wav, js, man = detector_probe.write_detector_probe(
                args.out, model, cfg, markers=markers, bit_depth=args.bit_depth)
        else:
            cfg = stereo_link_probe.StereoLinkConfig(sample_rate=args.sr)
            wav, js, man = stereo_link_probe.write_stereo_link_probe(
                args.out, model, cfg, markers=markers, bit_depth=args.bit_depth)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    _make_probe_report(man, wav, js)
    return 0


def _probe_audio(path: str) -> tuple[np.ndarray, int]:
    x, sr = read_wav(path)
    return x, sr


def cmd_analyze_hysteresis(args: argparse.Namespace) -> int:
    from . import hysteresis_probe as hp
    try:
        res = hp.analyze_hysteresis(args.probe, args.recorded, args.manifest)
        if args.model:
            import dataclasses
            model = _load_model_arg(args.model)
            audio, sr = _probe_audio(args.probe)
            manifest = json.loads(Path(args.manifest or Path(args.probe).with_name("probe.json")
                                        ).read_text(encoding="utf-8"))

            def simulate(h: float) -> np.ndarray:
                m = dataclasses.replace(model, hysteresis_db=float(h))
                _, gr = UniversalCompressor(m, sr, 1).process(audio[:, :1], record_gr=True)
                return hp.settled_from_gr(gr, manifest, sr)

            if res.get("valid", True):
                res["fit"] = hp.fit_hysteresis(simulate, res)
    except (ValueError, FileNotFoundError, StopIteration) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    jp = hp.save_hysteresis(res, args.out)
    print(f"wrote {jp}")
    if res.get("markers"):
        _print_markers(res["markers"])
    if not res.get("valid", True):
        print(f"error: invalid take: {'; '.join(res['reasons'])}", file=sys.stderr)
        return 3
    for name, st in res["staircases"].items():
        print(f"  dwell {st['dwell_s']:g} s: loop width {st['width_db']} dB, "
              f"max up/down GR gap {st['max_gap_db']} dB, max drift {st['max_drift_db']:.2f} dB")
    print(f"  verdict: {res['verdict']} ({'; '.join(res['reasons'])})")
    if "fit" in res:
        f = res["fit"]
        print(f"  fit: h {f['h_db']:.2f} dB, error {f['error_db']:.3f} dB (h = 0: "
              f"{f['error_at_zero_db']:.3f} dB), significant: {f['significant']}")
        if not f["significant"]:
            print("  note: the model must apply hysteresis_db (Revision 8 DSP) for the fit to move")
    return 0


def cmd_analyze_detector(args: argparse.Namespace) -> int:
    from . import detector_probe as dp
    try:
        res = dp.analyze_detector(args.probe, args.recorded, args.manifest)
        if args.model:
            import dataclasses
            model = _load_model_arg(args.model)
            audio, sr = _probe_audio(args.probe)
            manifest = json.loads(Path(args.manifest or Path(args.probe).with_name("probe.json")
                                        ).read_text(encoding="utf-8"))

            def simulate(params: dict) -> np.ndarray:
                m = dataclasses.replace(model, **params)
                _, gr = UniversalCompressor(m, sr, 1).process(audio[:, :1], record_gr=True)
                return gr[:, 0]

            if res.get("valid", True):
                res["fit"] = dp.fit_detector(simulate, res, manifest=manifest)
    except (ValueError, FileNotFoundError, StopIteration) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    jp = dp.save_detector(res, args.out)
    print(f"wrote {jp}")
    if res.get("markers"):
        _print_markers(res["markers"])
    if not res.get("valid", True):
        print(f"error: invalid take: {'; '.join(res['reasons'])}", file=sys.stderr)
        return 3
    print("  rate Hz   |H|    phase deg   GR mean dB")
    for r in res["rates"]:
        if r.get("valid"):
            print(f"  {r['rate_hz']:7.2f}  {r['mag']:6.3f}  {r['phase_deg']:9.1f}  {r['gr_mean_db']:9.2f}")
    fo = res["first_order"]
    if fo.get("tau_ms") is not None:
        print(f"  first order: H0 {fo['h0']:.3f}, tau {fo['tau_ms']:.1f} ms, corner {fo['corner_hz']:.1f} Hz")
    if "fit" in res:
        f = res["fit"]
        print(f"  best candidate {f['best']['params']}: error {f['best']['error']:.4f} "
              f"(current {f['current']['error']:.4f}), improvement {f['improvement'] * 100:.0f} %, "
              f"improved: {f['improved']}")
    return 0


def cmd_analyze_stereo_link(args: argparse.Namespace) -> int:
    from . import stereo_link_probe as sp
    try:
        model = _load_model_arg(args.model)
        res = sp.analyze_stereo_link(args.probe, args.recorded, model, args.manifest)
    except (ValueError, FileNotFoundError, StopIteration) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    jp = sp.save_stereo_link(res, args.out)
    print(f"wrote {jp}")
    if res.get("markers"):
        _print_markers(res["markers"])
    if not res.get("valid", True):
        print(f"error: invalid take: {'; '.join(res['reasons'])}", file=sys.stderr)
        return 3
    for w in res["warnings"]:
        print(f"warning: {w}")
    print("  shape errors (dB rms, one offset per candidate removed): "
          + ", ".join(f"{k} {v:.2f}" for k, v in res["errors"].items()))
    print("  offsets (dB): " + ", ".join(f"{k} {v:+.2f}" for k, v in res["offsets"].items()))
    for k, v in res["classification"].items():
        print(f"  {k:<6}: {v['best']} (margin {v['margin_db']:.2f} dB vs {v['margin_threshold_db']:.2f}, cell SE {v['se_db']:.3f} dB, "
              f"confidence {v['confidence']:.2f}"
              f"{', AMBIGUOUS' if v['ambiguous'] else ''})")
    print(f"  detected stereo link: {res['link']}" + (" (ambiguous)" if res["ambiguous"] else ""))
    return 0


def cmd_fit_gr_distortion(args: argparse.Namespace) -> int:
    from . import gr_distortion_fit as gf
    try:
        dist = gf.load_distortion(args.distortion)
        model = _load_model_arg(args.model)
        ref = None
        if not args.no_reference:
            try:
                ref = gf.reference_analysis(dist, model, Path(args.out) / "reference")
            except Exception as exc:     # any render / analysis failure: do not fit without it silently
                print(f"error: the reference render failed ({type(exc).__name__}: {exc}); fix it or "
                      "pass --no-reference to fit without subtracting the model's own harmonics",
                      file=sys.stderr)
                return 2
        res = gf.gr_distortion_fit(dist, model, method=args.method, reference=ref)
    except (ValueError, FileNotFoundError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    jp = gf.save_gr_distortion_fit(res, args.out)
    print(f"wrote {jp}")
    for w in res.get("warnings", []):
        print(f"warning: {w}")
    print(f"  method {res['method']}, {res['n_steps']} steps, carriers {res['carriers_hz']}")
    print(f"  fit k2 {res.get('fit_k2')}, k3 {res.get('fit_k3')}")
    if res.get("explained") is not None:
        print(f"  explained {res['explained']:.2f}, quadrature ratio {res['quad_ratio']:.2f}, "
              f"steps above the floor {res['n_above_floor']}/{res['n_active_steps']}")
    print(f"  gr_dist_enabled: {res['enabled']} ({'; '.join(res['reasons'])})")
    return 0


def cmd_fit_release(args: argparse.Namespace) -> int:
    from .release_shape import fit_release_shape, params_for_form
    result = json.loads(Path(args.dynamics).read_text(encoding="utf-8"))
    if result.get("kind") != "complens_dynamics_analysis":
        print(f"error: {args.dynamics}: not a dynamics analysis result", file=sys.stderr)
        return 2
    params = _load_model_arg(args.model)
    try:
        new, report = fit_release_shape(result, params, fit_hold=args.fit_hold)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.form != "combined":
        new = params_for_form(params, report, args.form)
    save_params(new, args.out)
    print(f"wrote {args.out}")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(report["markdown"], encoding="utf-8")
        print(f"wrote {args.report}")
    f = report["forms"][args.form]
    print(f"  {args.form}: release_ms {f['release_ms']:.1f}, release_lin_db_s "
          f"{f['release_lin_db_s']:.2f}, hold_ms {f['hold_ms']:.1f}, RMSE {f['rmse_db']:.3f} dB")
    for fl in f["flags"]:
        print(f"warning: {fl}")
    if report["depth_trend"]:
        print(f"warning: {report['depth_trend']}")
    return 0


def cmd_fit_opto(args: argparse.Namespace) -> int:
    from .opto_fit import resolve_engine, run_fit_opto, run_fit_opto_v2, write_rest_analysis
    sdir = Path(args.session)
    engine = resolve_engine(args.engine)
    print(f"engine: {engine}" + (f" (device {args.device})" if engine == "torch" else ""))
    for sub_dir in ("01_main", "02_dynamics"):
        if not (sdir / sub_dir).is_dir():
            print(f"error: {sdir}: expected a session folder with 01_main and 02_dynamics",
                  file=sys.stderr)
            return 2
    if args.rest_from_tails:
        rc = write_rest_analysis(sdir, scratch=args.scratch)
        print(f"rest-corrected analysis written: g0 {rc['g0_original_db']:.3f} -> {rc['g0_db']:.3f} dB")
    if args.joint_main:
        if len(args.cross_session) > 1:
            print("error: --joint-main takes at most one --cross-session", file=sys.stderr)
            return 2
        rep = run_fit_opto_v2(sdir, out_dir=args.out,
                              cross_session=args.cross_session[0] if args.cross_session else None,
                              scratch=args.scratch, quick=args.quick, seed=args.seed,
                              workers=args.workers, v1_json=args.v1_json, variants=args.variants,
                              t90_mu=args.t90_weight, model_name=args.model_name, engine=engine,
                              device=args.device, budget_s=args.budget_s)
        print(f"recommended: {rep['recommended']}")
        for n, r in rep["variants"].items():
            v = r.get("audio", {}).get("s2", {}).get("validation", {})
            print(f"  {n}: params {r['control']['n_params']}, held-out "
                  f"{r['control']['dyn']['holdout_rmse_db']:.3f} dB, S2 validation GR RMSE "
                  f"{v.get('gr_rmse_db')} attack {v.get('attack_rmse_db')} release {v.get('release_rmse_db')}")
        return 0
    rep = run_fit_opto(sdir, out_dir=args.out, cross_sessions=args.cross_session,
                       scratch=args.scratch, validate=not args.no_validate, quick=args.quick,
                       seed=args.seed, workers=args.workers, model_name=args.model_name, engine=engine,
                       device=args.device, budget_s=args.budget_s)
    print(f"recommended: {rep['recommended']}")
    for obj, vs in rep["primary"]["objectives"].items():
        for n, v in vs.items():
            print(f"  [{obj}] {n}: params {v['n_params']}, train {v['train_rmse_db']:.3f} dB, "
                  f"held-out {v['holdout_rmse_db']:.3f} dB, BIC {v['bic']:.0f}")
    return 0


def cmd_fit_opto_project(args: argparse.Namespace) -> int:
    from .opto_torch import fit_project_behaviour
    try:
        rep = fit_project_behaviour(args.project, args.take, form=args.form, variants=args.variants,
                                    device=args.device, budget_s=args.budget_s, objective=args.objective,
                                    seed=args.seed, plain=not args.no_plain, scratch=args.scratch,
                                    out_dir=args.out, model_name=args.model_name, log=print)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"recommended: {rep['recommended']} (device {rep['device']}, {rep['seconds_total']:.0f} s)")
    print("burst ms | level dBFS | t90 meas | t90 pred | end GR meas | end GR pred")
    for r in rep["t90_vs_burst"]:
        if r["group"] != "matrix":
            continue
        print(f"{r['burst_ms']:>8} | {r['level_db']:>10g} | {r['t90_meas_ms']} | {r['t90_pred_ms']} | "
              f"{r['end_gr_meas_db']} | {r['end_gr_pred_db']}")
    if args.out:
        print(f"written to {args.out}")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    result = analyze_capture(args.probe, args.processed, args.manifest,
                             validate=not args.no_validate,
                             bypass_path=args.bypass,
                             settings_path=args.settings,
                             validate_seconds=args.validate_seconds,
                             fit_dynamics=args.fit_dynamics)
    out = Path(args.out) if args.out else Path(args.processed).with_suffix("").parent / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    analysis_path = out / "analysis.json"
    save_analysis(result, analysis_path)
    save_params(model_from_analysis(result), out / "model.json")
    html_path = write_report(result, out / "report.html")
    print(f"wrote {analysis_path}")
    print(f"wrote {html_path}")
    _print_summary(result)
    if args.export:
        paths = write_hise_export(model_from_analysis(result), out / "hise",
                                  node_name=args.name, parametric=args.parametric,
                                  profile=args.profile)
        print("wrote HISE export:")
        for key, path in paths.items():
            print(f"  {key}: {path}")
        if args.node:
            node_path = write_node_json(model_from_analysis(result),
                                        out / "hise" / f"{args.name}.node.json",
                                        profile=args.profile)
            print(f"  node: {node_path}")
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    model_path = Path(args.model)
    data = json.loads(model_path.read_text(encoding="utf-8"))
    if data.get("kind") == "complens_analysis":
        p = model_from_analysis(data)
    elif "model" in data:
        p = CompressorParams.from_dict(data["model"])
    else:
        p = CompressorParams.from_dict(data)
    x, sr = read_wav(args.input)
    model = UniversalCompressor(p, sr, x.shape[1])
    y, _ = model.process(x)
    write_wav(args.output, y, sr, bit_depth=args.bit_depth)
    print(f"wrote {args.output} ({x.shape[0] / sr:.2f} s)")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    data = json.loads(Path(args.model).read_text(encoding="utf-8"))
    if data.get("kind") == "complens_analysis":
        p = model_from_analysis(data)
    elif "model" in data:
        p = CompressorParams.from_dict(data["model"])
    else:
        p = CompressorParams.from_dict(data)
    paths = write_hise_export(p, args.out, node_name=args.name,
                              parametric=args.parametric, profile=args.profile)
    for key, path in paths.items():
        print(f"wrote {key}: {path}")
    if args.node:
        node_path = write_node_json(p, Path(args.out) / f"{args.name}.node.json",
                                    profile=args.profile)
        print(f"wrote node: {node_path}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    data = json.loads(Path(args.analysis).read_text(encoding="utf-8"))
    path = write_report(data, args.out, title=args.title)
    print(f"wrote {path}")
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    from .batch import run_batch
    run_batch(args.root, args.out, validate=args.validate)
    return 0


def cmd_make_loop_test(args: argparse.Namespace) -> int:
    from .loop_test import write_loop_signal
    wav, man = write_loop_signal(args.out, sample_rate=args.sr, level_db=args.level_db)
    print(f"wrote {wav}")
    print(f"wrote {man}")
    return 0


def cmd_analyze_loop(args: argparse.Namespace) -> int:
    from .loop_test import analyze_loop
    try:
        played, sr = read_wav(args.played)
        rec, sr2 = read_wav(args.recorded)
        if sr != sr2:
            print(f"error: sample rate mismatch: played {sr} Hz, recorded {sr2} Hz",
                  file=sys.stderr)
            return 2
        mp = Path(args.manifest) if args.manifest else Path(args.played).with_name("loop.json")
        manifest = json.loads(mp.read_text(encoding="utf-8"))
        res = analyze_loop(played, rec, manifest, sr, channel=args.channel)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"loop test {res['verdict']}: latency {res['latency_samples']} samples, "
          f"gain {res['loop_gain_db']} dB, noise {res['noise_floor_db']} dBFS, "
          f"headroom {res['headroom_db']} dB, drift {res['drift_ppm']} ppm"
          + ("; " + "; ".join(res["reasons"]) if res["reasons"] else ""))
    return 2 if res["verdict"] == "fail" else 0


def cmd_selftest(args: argparse.Namespace) -> int:
    from .selftest import run_selftest
    return run_selftest(Path(args.out), quick=args.quick)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="complens",
        description="Measure an unknown compressor, fit a universal model, and export HISE code.",
    )
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    q = sub.add_parser("probe", help="generate the measurement probe WAV + manifest")
    q.add_argument("--out", required=True)
    q.add_argument("--sr", type=int, default=48000)
    q.add_argument("--channels", type=int, default=2, choices=(1, 2))
    q.add_argument("--bit-depth", type=int, default=32, choices=(16, 24, 32))
    q.add_argument("--quick", action="store_true", help="shorter, less accurate probe")
    q.add_argument("--long-release", action="store_true",
                   help="15 s release tails for optical/vari-mu compressors")
    q.add_argument("--slow-static", action="store_true",
                   help="6 s static steps and 2 s resets (slow-release units)")
    q.add_argument("--markers", action="store_true",
                   help="add alignment clicks (start and end) to measure latency and clock drift")
    q.set_defaults(func=cmd_probe)

    a = sub.add_parser("analyze", help="analyse a rendered probe")
    a.add_argument("probe")
    a.add_argument("processed")
    a.add_argument("--manifest", default=None)
    a.add_argument("--out", default=None)
    a.add_argument("--bypass", default=None,
                   help="optional render of the same probe through the bypassed unit")
    a.add_argument("--settings", default=None,
                   help="optional JSON file with the front-panel settings for this capture")
    a.add_argument("--no-validate", action="store_true")
    a.add_argument("--validate-seconds", type=float, default=60.0,
                   help="length of the model-vs-capture validation excerpt; 0 = full probe")
    a.add_argument("--fit-dynamics", action="store_true",
                   help="refine attack/release against the measured GR envelopes")
    a.add_argument("--export", action="store_true", help="also write HISE code next to the report")
    a.add_argument("--parametric", action="store_true",
                   help="export a fully parametric gain computer instead of the measured curve")
    a.add_argument("--profile", default="clone", choices=profile_names(),
                   help="control surface: clone, la2a, fairchild, fet or vca")
    a.add_argument("--node", action="store_true",
                   help="with --export: also write the runtime-node <name>.node.json")
    a.add_argument("--name", default="universal_compressor")
    a.set_defaults(func=cmd_analyze)

    pd = sub.add_parser("probe-dynamics",
                        help="generate the dynamics (programme-dependent release) probe")
    pd.add_argument("--out", required=True)
    pd.add_argument("--model", default=None,
                    help="model.json / analysis.json: target input levels per GR depth")
    pd.add_argument("--sr", type=int, default=48000)
    pd.add_argument("--channels", type=int, default=2, choices=(1, 2))
    pd.add_argument("--bit-depth", type=int, default=32, choices=(16, 24, 32))
    pd.add_argument("--seed", type=int, default=20261102)
    pd.add_argument("--quick", action="store_true", help="reduced matrix (2 depths x 5 durations)")
    pd.add_argument("--tail", type=float, default=15.0, help="tail T after each burst; at least 15 s")
    pd.add_argument("--rest", type=float, default=8.0, help="pilot rest before each reference burst")
    pd.add_argument("--ref-tail", type=float, default=None,
                    help="pilot tail after the reference burst (default: the full tail T, so the "
                         "tail doubles as the rest before the main burst; a shorter value "
                         "shortens the probe but the main burst may start from a charged slow state)")
    pd.add_argument("--pilot-db", type=float, default=-45.0, help="pilot level, sine RMS dBFS")
    pd.add_argument("--markers", action="store_true",
                    help="add alignment clicks (start and end) to measure latency and clock drift")
    pd.set_defaults(func=cmd_probe_dynamics)

    ad = sub.add_parser("analyze-dynamics", help="analyse a rendered dynamics probe")
    ad.add_argument("probe")
    ad.add_argument("processed")
    ad.add_argument("--manifest", default=None, help="default: dynamics.json next to the probe")
    ad.add_argument("--out", default=None)
    ad.add_argument("--g0-mode", default="tail", choices=("tail", "after2s"),
                    help="rested-gain estimate: last 3 s of the rest (default) or all of it "
                         "after the first 2 s")
    ad.add_argument("--channel", type=int, default=0,
                    help="channel to analyse (default 0 = left/first). Only one channel is "
                         "analysed; a warning is printed if the other channel differs from it "
                         "by more than 0.5 dB RMS over the matrix cells")
    ad.set_defaults(func=cmd_analyze_dynamics)

    cm = sub.add_parser("check-markers",
                        help="measure latency and clock drift from the alignment clicks")
    cm.add_argument("probe", help="the marked probe (or calibration) WAV that was played")
    cm.add_argument("recorded", help="the recording of it")
    cm.add_argument("--manifest", default=None,
                    help="default: probe.json, dynamics.json or calibration.json next to the probe "
                         "(whichever has a markers block)")
    cm.add_argument("--channel", type=int, default=0)
    cm.add_argument("--out", default=None, help="write the result as JSON")
    cm.set_defaults(func=cmd_check_markers)

    sp = sub.add_parser("split-session",
                        help="cut one long recording of several marked probe files into one "
                             "recorded.wav per file")
    sp.add_argument("take", help="the long recording")
    sp.add_argument("--session-dir", default=None,
                    help="discover 00_calibration, 01_main, 01_attack, 01_distortion, 02_dynamics (wav + json) here and "
                         "write <sub>/recorded.wav and split_report.json in it")
    sp.add_argument("--probe", action="append", default=None, metavar="WAV[,MANIFEST]",
                    help="a probe file that was played (repeatable); manifest default: "
                         "probe.json/dynamics.json/calibration.json next to it")
    sp.add_argument("--out-dir", default=None,
                    help="with --probe: write <out-dir>/<probe folder name>/recorded.wav")
    sp.add_argument("--channel", type=int, default=0, help="channel scanned for clicks (default 0)")
    sp.add_argument("--pre", type=float, default=0.25, help="margin before the file, s")
    sp.add_argument("--post", type=float, default=0.25, help="margin after the file, s")
    sp.add_argument("--force", action="store_true", help="overwrite existing recorded.wav")
    sp.add_argument("--report", default=None, help="report path (default <dir>/split_report.json)")
    sp.set_defaults(func=cmd_split_session)

    aa = sub.add_parser("analyze-attack",
                        help="analyse a recording of the short attack probe (01_attack)")
    aa.add_argument("probe", help="the attack probe.wav that was played")
    aa.add_argument("recorded", help="the recording (e.g. from split-session)")
    aa.add_argument("--out", required=True, help="output directory (attack.json, attack_report.md)")
    aa.add_argument("--model", default=None, help="model.json: also render it on the probe and compare")
    aa.add_argument("--ref-release-ms", type=float, default=None,
                    help="release of the --model reference render (single exponential); default: "
                         "release_ms from settings.json next to the recording, else 100")
    aa.add_argument("--manifest", default=None, help="probe manifest (default probe.json next to the probe)")
    aa.set_defaults(func=cmd_analyze_attack)

    ad = sub.add_parser("analyze-distortion",
                        help="analyse a recording of the distortion probe (01_distortion): "
                             "harmonics, THD and the gain-reduction element's share")
    ad.add_argument("probe", help="the distortion probe.wav that was played")
    ad.add_argument("recorded", help="the recording with the COMPRESSOR switch in (from split-session)")
    ad.add_argument("--out", required=True, help="output directory (distortion.json, distortion_report.md)")
    ad.add_argument("--bypass", default=None,
                    help="recording of the same probe with the COMPRESSOR switch out (enables method 1)")
    ad.add_argument("--model", default=None, help="model.json: also report the model's predicted GR per step")
    ad.add_argument("--manifest", default=None, help="probe manifest (default probe.json next to the probe)")
    ad.set_defaults(func=cmd_analyze_distortion)

    dr = sub.add_parser("distortion-vs-release",
                        help="THD of the main probe's sidechain tones (40 Hz ... 10 kHz) per release setting")
    dr.add_argument("dirs", nargs="+", help="session folders (e.g. rel_0.1 rel_0.3 ...) with <sub>/recorded.wav")
    dr.add_argument("--sub", default="01_main", help="probe folder inside each session folder")
    dr.add_argument("--out", required=True, help="output directory (distortion_vs_release.json / .md)")
    dr.set_defaults(func=cmd_distortion_vs_release)

    mk = sub.add_parser("make-probe",
                        help="write a Revision 8 probe (hysteresis, detector or stereo-link), levels "
                             "planned from a reference model")
    mk.add_argument("kind", choices=("hysteresis", "detector", "stereo-link"))
    mk.add_argument("--model", required=True, help="reference model.json / analysis.json (static curve)")
    mk.add_argument("--out", required=True)
    mk.add_argument("--sr", type=int, default=48000)
    mk.add_argument("--bit-depth", type=int, default=32, choices=(16, 24, 32))
    mk.add_argument("--no-markers", action="store_true", help="omit the alignment clicks")
    mk.set_defaults(func=cmd_make_probe)

    ah = sub.add_parser("analyze-hysteresis",
                        help="analyse a recording of the hysteresis probe: loop width per dwell, verdict")
    ah.add_argument("probe")
    ah.add_argument("recorded")
    ah.add_argument("--out", required=True, help="output directory (hysteresis.json)")
    ah.add_argument("--manifest", default=None, help="probe manifest (default probe.json next to the probe)")
    ah.add_argument("--model", default=None,
                    help="model.json: also fit h by simulating it (needs a DSP that applies hysteresis_db)")
    ah.set_defaults(func=cmd_analyze_hysteresis)

    ade = sub.add_parser("analyze-detector",
                         help="analyse a recording of the detector probe: complex transfer per AM rate")
    ade.add_argument("probe")
    ade.add_argument("recorded")
    ade.add_argument("--out", required=True, help="output directory (detector.json)")
    ade.add_argument("--manifest", default=None, help="probe manifest (default probe.json next to the probe)")
    ade.add_argument("--model", default=None,
                     help="model.json: also pick the best detector type / window / release against it")
    ade.set_defaults(func=cmd_analyze_detector)

    asl = sub.add_parser("analyze-stereo-link",
                         help="analyse a recording of the stereo link probe: detect max / mean / sum / independent")
    asl.add_argument("probe")
    asl.add_argument("recorded")
    asl.add_argument("--model", required=True, help="reference model.json (static curve and detector)")
    asl.add_argument("--out", required=True, help="output directory (stereo_link.json)")
    asl.add_argument("--manifest", default=None, help="probe manifest (default probe.json next to the probe)")
    asl.set_defaults(func=cmd_analyze_stereo_link)

    fg = sub.add_parser("fit-gr-distortion",
                        help="fit the gain-reduction distortion coefficients k2 / k3 from distortion.json")
    fg.add_argument("distortion", help="distortion.json from analyze-distortion")
    fg.add_argument("--model", required=True,
                    help="reference model.json: its input gain and static GR enter the fit, and it is "
                         "rendered on the probe so that its own harmonics are subtracted")
    fg.add_argument("--no-reference", action="store_true",
                    help="do not render the reference model (its gain ripple then counts as GR distortion)")
    fg.add_argument("--method", default="auto", choices=("auto", "m1_in", "m2"))
    fg.add_argument("--out", required=True, help="output directory (gr_distortion_fit.json)")
    fg.set_defaults(func=cmd_fit_gr_distortion)

    fr = sub.add_parser("fit-release",
                        help="fit the release shape (exponential / linear / mixed in dB) "
                             "from a dynamics analysis")
    fr.add_argument("dynamics", help="dynamics_results.json from analyze-dynamics")
    fr.add_argument("--model", required=True, help="model.json to start from")
    fr.add_argument("--out", required=True, help="fitted model.json to write")
    fr.add_argument("--report", default=None, help="markdown report to write")
    fr.add_argument("--no-fit-hold", dest="fit_hold", action="store_false",
                    help="keep the input hold_ms instead of fitting it (0..100 ms, fitted by default)")
    fr.add_argument("--form", default="combined", choices=("combined", "exponential", "linear"),
                    help="which fitted form to write (default combined)")
    fr.set_defaults(func=cmd_fit_release)

    fo = sub.add_parser("fit-opto",
                        help="fit the opto release model (parallel branches with exposure "
                             "memory) to a dynamics capture; writes model_la2a_opto.json, "
                             "opto_fit.md and opto_fit.json")
    fo.add_argument("session", help="session folder with 01_main/ and 02_dynamics/ (both "
                                    "analysed: 01_main/analysis/model.json and "
                                    "02_dynamics/analysis/dynamics.json)")
    fo.add_argument("--out", default=None, help="output folder (default: the session folder)")
    fo.add_argument("--cross-session", action="append", default=[], metavar="DIR",
                    help="another session folder: predict it with the fitted release "
                         "parameters and refit jointly (repeatable)")
    fo.add_argument("--scratch", default=None, help="folder for the cached 1 ms trace")
    fo.add_argument("--no-validate", action="store_true",
                    help="skip the audio-rate checks (main-probe validation, release taus)")
    fo.add_argument("--quick", action="store_true", help="smaller search (smoke test only)")
    fo.add_argument("--seed", type=int, default=20261128)
    fo.add_argument("--workers", type=int, default=1,
                    help="processes for the variant fits and the audio-rate checks (default 1)")
    fo.add_argument("--model-name", default="la2a",
                    help="name in the output model file model_<name>_opto.json (default la2a)")
    fo.add_argument("--rest-from-tails", action="store_true",
                    help="first re-run analyze-dynamics with the rested gain g0 taken from the "
                         "recovered 15 s tails after short bursts (for slow auto releases that leave "
                         "the unit compressed after the level reference); writes "
                         "02_dynamics/analysis/dynamics_rest.json, which the fit then uses")
    fo.add_argument("--joint-main", action="store_true",
                    help="v2: joint fit on the dynamics probe and the main-probe segments with the "
                         "level / history attack and creep variants; writes opto_fit_v2.md/json and "
                         "model_la2a_opto.json (the previous one is kept as model_la2a_opto_v1.json)")
    fo.add_argument("--v1-json", default=None,
                    help="--joint-main: opto_fit.json of the dynamics-only fit that seeds the search "
                         "(default: <out>/opto_fit.json)")
    fo.add_argument("--variants", action="append", default=None, metavar="NAME",
                    help="--joint-main: only these variants (base, lvl, hist, lvl+hist, creep, "
                         "lvl+hist+creep, lvl+hist+histmid); repeatable")
    fo.add_argument("--t90-weight", type=float, default=1.0,
                    help="--joint-main: weight of the t90 log-ratio term (dB^2 per ln^2) in the joint "
                         "objective (default 1)")
    fo.add_argument("--engine", default="auto", choices=("numpy", "torch", "auto"),
                    help="fitting engine: numpy (CPU, Nelder-Mead, slow) or torch (batched CMA-ES + "
                         "gradient polish, GPU when available); auto = torch when CUDA is available "
                         "(default)")
    fo.add_argument("--device", default="auto",
                    help="--engine torch: torch device (auto = cuda if available, else cpu)")
    fo.add_argument("--budget-s", type=float, default=None,
                    help="--engine torch: wall seconds per variant fit (default 150, 30 with --quick)")
    fo.set_defaults(func=cmd_fit_opto)

    fp = sub.add_parser("fit-opto-project",
                        help="fit the opto release (sum form) or the SSL-style max form to a wizard "
                             "project's dynamics take on the GPU (torch)")
    fp.add_argument("project", help="wizard project folder (project.json, plan.json, takes/)")
    fp.add_argument("take", help="dynamics take id or folder (dyn_opto, dyn_auto, dyn_r*, 03_dyn_opto)")
    fp.add_argument("--form", default="sum", choices=("sum", "max"),
                    help="opto_combine form: sum (opto) or max (SSL-style auto); default sum")
    fp.add_argument("--variants", action="append", default=None, metavar="NAME",
                    help='variant name, e.g. "opto K=3 +dose" or "opto K=2 max +dose" (repeatable; '
                         "default: K=3 +dose and K=2 +dose, or the two max variants)")
    fp.add_argument("--device", default="auto", help="torch device (auto = cuda if available, else cpu)")
    fp.add_argument("--budget-s", type=float, default=None, help="wall seconds per variant fit (default 60)")
    fp.add_argument("--objective", default="logtime_t90", choices=("rmse", "logtime_t90"))
    fp.add_argument("--seed", type=int, default=20261128)
    fp.add_argument("--no-plain", action="store_true", help="skip the single / combined comparison fits")
    fp.add_argument("--out", default=None, help="folder for opto_fit_project.json/.md and the model json "
                                                "(nothing is written into the project)")
    fp.add_argument("--scratch", default=None, help="folder for the cached 1 ms trace")
    fp.add_argument("--model-name", default=None, help="name for model_<name>_opto.json")
    fp.set_defaults(func=cmd_fit_opto_project)

    r = sub.add_parser("render", help="render a fitted model over a WAV file")
    r.add_argument("model")
    r.add_argument("input")
    r.add_argument("output")
    r.add_argument("--bit-depth", type=int, default=32, choices=(16, 24, 32))
    r.set_defaults(func=cmd_render)

    e = sub.add_parser("export", help="generate C++, SNEX and network XML for HISE")
    e.add_argument("model")
    e.add_argument("--out", required=True)
    e.add_argument("--name", default="universal_compressor")
    e.add_argument("--parametric", action="store_true",
                   help="use threshold/ratio/knee formula instead of the measured curve")
    e.add_argument("--profile", default="clone", choices=profile_names(),
                   help="control surface: clone, la2a, fairchild, fet or vca")
    e.add_argument("--node", action="store_true",
                   help="also write <name>.node.json for the runtime CompLensComp node")
    e.set_defaults(func=cmd_export)

    rep = sub.add_parser("report", help="write an HTML report from analysis.json")
    rep.add_argument("analysis")
    rep.add_argument("--out", required=True)
    rep.add_argument("--title", default=None)
    rep.set_defaults(func=cmd_report)

    b = sub.add_parser("batch", help="analyse one capture per front-panel setting")
    b.add_argument("root")
    b.add_argument("--out", default=None)
    b.add_argument("--validate", action="store_true")
    b.set_defaults(func=cmd_batch)

    ml = sub.add_parser("make-loop-test",
                        help="write the loop-test signal (loop.wav + loop.json)")
    ml.add_argument("--out", required=True)
    ml.add_argument("--sr", type=int, default=48000)
    ml.add_argument("--level-db", type=float, default=-18.0)
    ml.set_defaults(func=cmd_make_loop_test)

    al = sub.add_parser("analyze-loop",
                        help="analyse a recording of the loop-test signal")
    al.add_argument("played")
    al.add_argument("recorded")
    al.add_argument("--manifest", default=None, help="default: loop.json next to PLAYED")
    al.add_argument("--channel", type=int, default=0)
    al.add_argument("--out", required=True, help="result JSON")
    al.set_defaults(func=cmd_analyze_loop)

    st = sub.add_parser("selftest", help="run a synthetic end-to-end validation")
    st.add_argument("--out", default="selftest")
    st.add_argument("--quick", action="store_true")
    st.set_defaults(func=cmd_selftest)

    from . import wizard_engine
    wizard_engine.register(sub)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
