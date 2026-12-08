"""Engine commands for the guided CompLens Capture Wizard.

Spec: docs/wizard-design.md, "Revision 5 - guided flow". The JUCE app is built
against the file names and JSON schemas here, so they are fixed:

* ``probe-library``      phase-1 probes (calibration, loop, screen, main, main_long,
                         dynamics_generic) + ``library.json``
* ``plan``               questionnaire -> ``plan.json`` (take list)
* ``make-session-probes`` phase-2 probes tailored to the reference model
* ``analyze-calibration`` GR at the reference level -> verdict + suggestion
* ``analyze-take``       run the right analysis for one recorded take
* ``finalize``           analyse the missing takes, write ``deliverables/``

Project layout notes (multi-mode units):

* ``session_probes/`` holds the phase-2 probes (``library.json`` plus one folder
  per kind). When the questionnaire has modes, each mode gets its own folder
  ``session_probes/<slug>/`` (``<slug>/library.json``, ``<slug>/attack/probe.wav``,
  ...), tailored from that mode's reference model ``reference_model_<slug>.json``.
  ``make-session-probes --project DIR`` writes all of them.
* ``reference_model.json`` is the reference model of the FIRST mode in plan order
  (plan.json, else the project.json questionnaire), not of the first folder.
  ``reference_model_<slug>.json`` exists for every mode. Without modes only
  ``reference_model.json`` exists and the probes are in ``session_probes/``.
* ``deliverables/`` has ``model.json``, ``report.html`` and ``hise/`` for the
  first mode and ``model_<slug>.json``, ``report_<slug>.html``, ``hise_<slug>/``
  for the others; outputs of modes no longer in the plan are removed.
* take.json probe paths may be relative to the project folder.

Every command prints a short summary and, with ``--json``, one final line
``RESULT <json>`` on stdout. Exit codes: 0 success, 2 verdict fail, 1 error.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from .audio import read_wav, write_wav

LIBRARY_VERSION = 5          # 2: "screen" probe; 3: hysteresis / detector / stereo_link session probes;
                             # 4: main / main_long sweeps stop at -4 dB RMS (they clipped at full scale);
                             # 5: dynamics_generic gains the partial-release ladder cells (release_ladder)
CAL_LEVEL_DB = -18.0
CAL_TONE_S = 3.0
CAL_SILENCE_S = 2.0
CAL_RAMP_S = 0.010
CAL_MEASURE_S = 1.0          # RMS measured over the last second of the tone
CAL_TAIL_GUARD_S = 0.05      # keep clear of the closing ramp
GR_OK = (4.0, 18.0)
GR_WARN = (1.0, 25.0)
GR_TARGET_DB = 10.0
GR_PER_DB_THRESHOLD = 0.75   # approximate GR change per dB of threshold move
SESSION_KINDS = ("dynamics", "attack", "distortion", "hysteresis", "detector", "stereo_link")
DEFAULT_SESSION_KINDS = ("dynamics", "attack", "distortion", "hysteresis", "detector")
REV8_PROBES = ("hysteresis", "detector", "stereo_link")     # Revision 8 session probes (analysed per take)


class WizardError(Exception):
    """A user-facing error (bad input, missing file). Exit code 1."""


# ---------------------------------------------------------------------------
# plumbing: JSON, RESULT line, error handling
# ---------------------------------------------------------------------------

def _jsonable(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def _clean(o: Any) -> Any:
    """Replace NaN / inf with None (strict JSON)."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return _clean(o.item())
    return o


def _write_json(path: Path | str, obj: Any) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(_clean(obj), indent=2, default=_jsonable), encoding="utf-8")
    return p


def _read_json(path: Path | str) -> Any:
    p = Path(path)
    if not p.exists():
        raise WizardError(f"file not found: {p}")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise WizardError(f"{p}: not valid JSON ({exc})") from exc


def _rel(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def _within(path: Path, root: Path) -> bool:
    try:
        Path(os.path.normcase(os.path.abspath(path))).relative_to(
            Path(os.path.normcase(os.path.abspath(root))))
        return True
    except ValueError:
        return False


def _library_candidates(p: Path, project: Path) -> list[Path]:
    """Where a library probe path (``.../probes/<rate>/<tail>``) may live now: the folder named
    by COMPLENS_PROBE_LIBRARY (the ``<rate>`` folder or its parent), the per-user probe folder
    ``%LOCALAPPDATA%/CompLensWizard/probes`` and ``<project>/probes``."""
    parts = p.parts
    for i in range(len(parts) - 3, -1, -1):
        if parts[i].lower() == "probes" and parts[i + 1].isdigit():
            rate, tail = parts[i + 1], Path(*parts[i + 2:])
            break
    else:
        return []
    roots: list[Path] = []
    env = os.environ.get("COMPLENS_PROBE_LIBRARY")
    if env:
        roots += [Path(env) / rate, Path(env)]
    local = os.environ.get("LOCALAPPDATA")
    if local:
        roots.append(Path(local) / "CompLensWizard" / "probes" / rate)
    roots.append(project / "probes" / rate)
    return [r / tail for r in roots]


def resolve_take_path(project: Path | str, value: Any) -> Path:
    """Absolute path of a probe file named in take.json.

    * relative paths are relative to the project folder;
    * an absolute path that contains ``session_probes`` and is missing, or lies outside the
      project, is re-rooted: the tail after ``session_probes`` is looked up in
      ``<project>/session_probes`` (so a copied or moved project reads its own files, even while
      the original still exists). If the re-rooted file is not there the original is used when it
      exists;
    * a library probe outside the project is used as is when it exists, else it is looked up in the
      current library folders (:func:`_library_candidates`).
    The first path that exists wins; with none, the (re-rooted) candidate is returned so the caller
    can report it as missing."""
    project = Path(project)
    p = Path(str(value))
    if not p.is_absolute():
        return project / p
    parts = p.parts
    if "session_probes" in parts and (not p.exists() or not _within(p, project)):
        i = len(parts) - 1 - parts[::-1].index("session_probes")
        cand = project / "session_probes" / Path(*parts[i + 1:])
        if cand.exists() or not p.exists():
            return cand
        return p
    if p.exists():
        return p
    for c in _library_candidates(p, project):
        if c.exists():
            return c
    return p


def _execute(args: argparse.Namespace, name: str,
             fn: Callable[[argparse.Namespace], tuple[int, dict[str, Any]]]) -> int:
    """Run a command body that returns (exit code, result dict)."""
    t0 = time.time()
    try:
        rc, payload = fn(args)
        payload = {"ok": rc == 0, "command": name, **payload}
    except WizardError as exc:
        print(f"error: {exc}", file=sys.stderr)
        rc, payload = 1, {"ok": False, "command": name, "error": str(exc)}
    except Exception as exc:  # noqa: BLE001 - any engine failure is an exit-1 error
        traceback.print_exc(file=sys.stderr)
        msg = f"{type(exc).__name__}: {exc}"
        print(f"error: {msg}", file=sys.stderr)
        rc, payload = 1, {"ok": False, "command": name, "error": msg}
    payload["exit_code"] = rc
    payload["elapsed_s"] = round(time.time() - t0, 2)
    if getattr(args, "json", False):
        print("RESULT " + json.dumps(_clean(payload), default=_jsonable, separators=(",", ":")),
              flush=True)
    return rc


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")
    return s or "mode"


def _db(x: float) -> float:
    return 20.0 * math.log10(max(float(x), 1e-12))


def _rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def _load_params(path: Path | str):
    """CompressorParams from a model.json, an analysis.json or a {"model": ...} file."""
    from .analysis import model_from_analysis
    from .model import CompressorParams
    data = _read_json(path)
    if not isinstance(data, dict):
        raise WizardError(f"{path}: not a model file")
    if data.get("kind") == "complens_analysis":
        return model_from_analysis(data)
    if "model" in data:
        return CompressorParams.from_dict(data["model"])
    return CompressorParams.from_dict(data)


# ---------------------------------------------------------------------------
# probe library (phase 1) and session probes (phase 2)
# ---------------------------------------------------------------------------

def main_config(sr: int):
    from .signals import ProbeConfig
    return ProbeConfig(sample_rate=sr, channels=1)


def main_long_config(sr: int):
    """Same recipe as ``complens probe --long-release --slow-static`` (mono)."""
    from .signals import ProbeConfig
    cfg = ProbeConfig(sample_rate=sr, channels=1)
    cfg.release_tail_s = max(cfg.release_tail_s, 15.0)
    cfg.include_program_noise = True
    cfg.burst_gap_s = max(cfg.burst_gap_s, 2.0)
    cfg.apply_slow_static()
    return cfg


def dynamics_config(sr: int):
    from .dynamics_probe import DynamicsConfig
    return DynamicsConfig.reduced_preset(sample_rate=sr, channels=1)


def build_calibration(sr: int, level_db: float = CAL_LEVEL_DB, tone_s: float = CAL_TONE_S,
                      silence_s: float = CAL_SILENCE_S) -> tuple[np.ndarray, dict[str, Any]]:
    """1 kHz tone at ``level_db`` RMS dBFS then silence, with alignment markers."""
    from .markers import add_markers
    n = int(round(tone_s * sr))
    t = np.arange(n) / sr
    tone = np.sin(2.0 * np.pi * 1000.0 * t) * (10.0 ** (level_db / 20.0)) * math.sqrt(2.0)
    nr = min(int(round(CAL_RAMP_S * sr)), n // 2)
    if nr > 0:
        w = 0.5 - 0.5 * np.cos(np.pi * np.arange(nr) / nr)
        tone[:nr] *= w
        tone[n - nr:] *= w[::-1]
    content = np.concatenate([tone, np.zeros(int(round(silence_s * sr)))])[:, None]
    audio, man = add_markers(content.astype(np.float32), None, sr)
    prefix = man["markers"]["prefix_samples"]
    man["kind"] = "complens_calibration"
    man["calibration"] = {
        "tone_hz": 1000.0, "level_db_rms": float(level_db),
        "tone_start": round(prefix / sr, 9), "tone_duration": round(n / sr, 9),
        "silence_start": round((prefix + n) / sr, 9),
        "silence_duration": round(silence_s, 9),
    }
    return audio.astype(np.float32), man


def _drop_template(d: Path) -> None:
    t = d / "settings.template.json"
    if t.exists():
        t.unlink()


def _w_calibration(d: Path, sr: int, bits: int) -> tuple[Path, Path, float]:
    d.mkdir(parents=True, exist_ok=True)
    audio, man = build_calibration(sr)
    write_wav(d / "calibration.wav", audio, sr, bit_depth=bits)
    _write_json(d / "calibration.json", man)
    return d / "calibration.wav", d / "calibration.json", float(man["duration"])


def _w_loop(d: Path, sr: int, bits: int) -> tuple[Path, Path, float]:
    from .loop_test import write_loop_signal
    wav, js = write_loop_signal(d, sample_rate=sr)
    return wav, js, float(json.loads(js.read_text(encoding="utf-8"))["duration"])


def _w_screen(d: Path, sr: int, bits: int) -> tuple[Path, Path, float]:
    from .memory_screen import write_screen_probe
    wav, js, man = write_screen_probe(d, sr, CAL_LEVEL_DB, bit_depth=bits, markers=True)
    return wav, js, float(man["duration"])


def _w_main(d: Path, sr: int, bits: int) -> tuple[Path, Path, float]:
    from .signals import write_probe
    wav, js = write_probe(d, main_config(sr), bit_depth=bits, markers=True)
    _drop_template(d)
    return wav, js, float(json.loads(js.read_text(encoding="utf-8"))["duration"])


def _w_main_long(d: Path, sr: int, bits: int) -> tuple[Path, Path, float]:
    from .signals import write_probe
    wav, js = write_probe(d, main_long_config(sr), bit_depth=bits, markers=True)
    _drop_template(d)
    return wav, js, float(json.loads(js.read_text(encoding="utf-8"))["duration"])


def _w_dynamics_generic(d: Path, sr: int, bits: int) -> tuple[Path, Path, float]:
    from .dynamics_probe import write_dynamics_probe
    wav, js, man = write_dynamics_probe(d, dynamics_config(sr), None, bit_depth=bits, markers=True)
    return wav, js, float(man["duration"])


LIBRARY_PROBES: list[tuple[str, str, str, Callable]] = [
    ("calibration", "calibration",
     "1 kHz reference tone at -18 dBFS RMS (3 s) then 2 s silence; plays before every take",
     _w_calibration),
    ("loop", "loop", "loop test: tone and silence to measure latency and loop gain", _w_loop),
    ("screen", "screen",
     "release-memory screen (<= 75 s): short vs long burst and rested vs after a hard hit, "
     "levels relative to the calibration tone; no model needed",
     _w_screen),
    ("main", "main",
     "unit-independent main probe: static curve, knee, timing, sidechain, distortion",
     _w_main),
    ("main_long", "main_long",
     "main probe with 15 s release tails and slow static steps (opto / vari-mu)", _w_main_long),
    ("dynamics_generic", "dynamics",
     "reduced dynamics probe at fixed levels (programme-dependent release), no model needed",
     _w_dynamics_generic),
]


def load_library(path: Path | str) -> dict[str, Any]:
    """Read a library.json given the folder or the file."""
    p = Path(path)
    if p.is_dir():
        p = p / "library.json"
    return _read_json(p)


# Folders of probes whose content changed after takes were recorded with an earlier version. A
# take.json names its probe file by path, so a changed probe goes to a new folder and the old file
# stays for the takes recorded with it (they are analysed against what was played). When one of
# these probes changes again, give it a new folder name too (e.g. main_v5).
LIBRARY_DIRS = {"main": "main_v4", "main_long": "main_long_v4", "dynamics_generic": "dynamics_generic_v5"}

# The library version in which each probe's content last changed (absent: 1, never changed), with what
# changed and whether a take recorded before it is worth re-recording. The wizard's copy is
# ProbeLibrary::revisionOf (wizard/Source/ProbeLibrary.cpp); it offers retakes of takes recorded with an
# older version when a project is opened. Update both with LIBRARY_VERSION (tests/test_wizard_engine.py
# checks they agree).
PROBE_REVISIONS: dict[str, tuple[int, str, bool]] = {
    "main": (4, "the top steps of the level sweeps clipped at full scale", False),
    "main_long": (4, "the top steps of the level sweeps clipped at full scale", False),
    "dynamics_generic": (5, "adds the partial-release ladder that tells feedback from feed-forward", True),
    "dynamics": (5, "adds the partial-release ladder that tells feedback from feed-forward", True),
}


def _library_complete(out: Path, sr: int) -> bool:
    lj = out / "library.json"
    if not lj.exists():
        return False
    try:
        lib = json.loads(lj.read_text(encoding="utf-8"))
    except ValueError:
        return False
    if lib.get("library_version") != LIBRARY_VERSION or int(lib.get("sample_rate", -1)) != int(sr):
        return False
    probes = lib.get("probes", {})
    if set(probes) != {p[0] for p in LIBRARY_PROBES}:
        return False
    return all((out / v["wav"]).exists() and (out / v["manifest"]).exists()
               for v in probes.values())


def _library_size(out: Path, lib: dict[str, Any]) -> int:
    total = (out / "library.json").stat().st_size
    for v in lib["probes"].values():
        for k in ("wav", "manifest"):
            total += (out / v[k]).stat().st_size
    return total


def make_library(out: Path, sr: int, force: bool = False, bits: int = 32,
                 log: Callable[[str], None] = print) -> dict[str, Any]:
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    if not force and _library_complete(out, sr):
        lib = json.loads((out / "library.json").read_text(encoding="utf-8"))
        return {"library": str(out / "library.json"), "sample_rate": sr, "skipped": True,
                "up_to_date": True, "size_bytes": _library_size(out, lib),
                "probes": sorted(lib["probes"]), "elapsed_s": round(time.time() - t0, 2)}
    probes: dict[str, Any] = {}
    for pid, kind, purpose, writer in LIBRARY_PROBES:
        t1 = time.time()
        wav, man, dur = writer(out / LIBRARY_DIRS.get(pid, pid), sr, bits)
        probes[pid] = {"wav": _rel(wav, out), "manifest": _rel(man, out),
                       "duration_s": round(dur, 3), "kind": kind, "purpose": purpose}
        log(f"  {pid:<17}{dur:8.1f} s  {wav.stat().st_size / 1e6:7.1f} MB  "
            f"({time.time() - t1:.1f} s to write)")
    lib = {"library_version": LIBRARY_VERSION, "sample_rate": int(sr), "probes": probes}
    _write_json(out / "library.json", lib)
    return {"library": str(out / "library.json"), "sample_rate": sr, "skipped": False,
            "up_to_date": False, "size_bytes": _library_size(out, lib),
            "probes": sorted(probes), "elapsed_s": round(time.time() - t0, 2)}


def cmd_probe_library(args: argparse.Namespace) -> int:
    def body(a: argparse.Namespace) -> tuple[int, dict[str, Any]]:
        out = Path(a.out)
        print(f"probe library {out} at {a.sr} Hz")
        res = make_library(out, int(a.sr), force=a.force, bits=a.bit_depth)
        if res["skipped"]:
            print("library is up to date; nothing to do (--force to regenerate)")
        print(f"{len(res['probes'])} probes, {res['size_bytes'] / 1e6:.1f} MB, "
              f"{res['elapsed_s']:.1f} s")
        return 0, res
    return _execute(args, "probe-library", body)


def _model_label(model_path: Path) -> str:
    return str(model_path)


def make_session_probes(model_path: Path, out: Path, sr: int, kinds: list[str],
                        carrier_hz: float, bits: int = 32,
                        pilot_db: Optional[float] = None,
                        log: Callable[[str], None] = print) -> dict[str, Any]:
    """Write the tailored probes. The dynamics pilot level is chosen here: the default
    (-45 dBFS) is tried first, and if the model says it already compresses, the level
    the probe builder suggests is used (one retry). ``pilot_db`` forces a level."""
    from .attack_probe import AttackConfig, write_attack_probe
    from .distortion_probe import DistortionConfig, write_distortion_probe
    from .dynamics_probe import write_dynamics_probe
    params = _load_params(model_path)
    out.mkdir(parents=True, exist_ok=True)
    probes: dict[str, Any] = {}
    chosen_pilot: Optional[float] = None
    for kind in kinds:
        t1 = time.time()
        d = out / kind
        if kind == "dynamics":
            cfg = dynamics_config(sr)
            cfg.model_path = str(model_path)
            if pilot_db is not None:
                cfg.pilot_db = float(pilot_db)
            try:
                wav, man_path, man = write_dynamics_probe(d, cfg, params, bit_depth=bits,
                                                          markers=True)
            except ValueError as exc:
                m = re.search(r"--pilot-db (-?[0-9.]+) or lower", str(exc))
                if pilot_db is not None or not m:
                    raise
                log(f"  pilot {cfg.pilot_db:.1f} dBFS is too high for this unit's model; "
                    f"retrying with {float(m.group(1)):.1f} dBFS")
                cfg = dynamics_config(sr)
                cfg.model_path = str(model_path)
                cfg.pilot_db = float(m.group(1))
                wav, man_path, man = write_dynamics_probe(d, cfg, params, bit_depth=bits,
                                                          markers=True)
            chosen_pilot = float(cfg.pilot_db)
            log(f"  dynamics pilot level: {chosen_pilot:.1f} dBFS")
            purpose = "dynamics probe with burst levels tailored to the reference model"
        elif kind == "attack":
            wav, man_path, man = write_attack_probe(
                d, params, AttackConfig(sample_rate=sr, carrier_hz=carrier_hz),
                markers=True, bit_depth=bits)
            purpose = "attack probe with burst levels tailored to the reference model"
        elif kind == "distortion":
            wav, man_path, man = write_distortion_probe(
                d, params, DistortionConfig(sample_rate=sr), markers=True, bit_depth=bits)
            purpose = "distortion probe (record twice: compressor in and out)"
        elif kind == "hysteresis":
            from .hysteresis_probe import HysteresisConfig, write_hysteresis_probe
            wav, man_path, man = write_hysteresis_probe(
                d, params, HysteresisConfig(sample_rate=sr), markers=True, bit_depth=bits)
            purpose = "hysteresis probe: 1 kHz staircase up and down at two dwell times"
        elif kind == "detector":
            from .detector_probe import DetectorConfig, write_detector_probe
            wav, man_path, man = write_detector_probe(
                d, params, DetectorConfig(sample_rate=sr), markers=True, bit_depth=bits)
            purpose = "detector probe: 1 kHz carrier amplitude-modulated 0.3 to 100 Hz"
        elif kind == "stereo_link":
            from .stereo_link_probe import StereoLinkConfig, write_stereo_link_probe
            wav, man_path, man = write_stereo_link_probe(
                d, params, StereoLinkConfig(sample_rate=sr), markers=True, bit_depth=bits)
            purpose = "stereo link probe (2 channels): channel B stepped against channel A"
        else:
            raise WizardError(f"unknown probe kind {kind!r}; use {', '.join(SESSION_KINDS)}")
        probes[kind] = {"wav": _rel(wav, out), "manifest": _rel(man_path, out),
                        "duration_s": round(float(man["duration"]), 3), "kind": kind,
                        "purpose": purpose}
        if kind == "dynamics":
            probes[kind]["pilot_db"] = chosen_pilot
        log(f"  {kind:<11}{man['duration']:8.1f} s  ({time.time() - t1:.1f} s to write)")
    lib = {"library_version": LIBRARY_VERSION, "sample_rate": int(sr), "probes": probes,
           "tailored_from": str(model_path)}
    _write_json(out / "library.json", lib)
    return {"library": str(out / "library.json"), "sample_rate": sr, "probes": sorted(probes),
            "pilot_db": chosen_pilot,
            "size_bytes": sum((out / v[k]).stat().st_size for v in probes.values()
                              for k in ("wav", "manifest"))}


def _plan_modes(project: Path) -> list[str]:
    """Mode names in plan order (plan.json, else the project.json questionnaire)."""
    modes: list[str] = []
    p = project / "plan.json"
    if p.exists():
        try:
            for t in json.loads(p.read_text(encoding="utf-8")).get("takes", []):
                m = t.get("mode")
                if m and m not in modes:
                    modes.append(m)
        except (ValueError, AttributeError):
            pass
    if not modes and (project / "project.json").exists():
        try:
            q = json.loads((project / "project.json").read_text(encoding="utf-8"))
            for m in (q.get("questionnaire") or {}).get("modes") or []:
                name = m.get("name") if isinstance(m, dict) else m
                if name and name not in modes:
                    modes.append(str(name))
        except (ValueError, AttributeError):
            pass
    return modes


def _plan_has_probe(project: Path, kind: str) -> bool:
    p = project / "plan.json"
    if not p.exists():
        return False
    try:
        return any(t.get("probe") == kind for t in json.loads(p.read_text(encoding="utf-8")).get("takes", []))
    except (ValueError, AttributeError):
        return False


def cmd_make_session_probes(args: argparse.Namespace) -> int:
    def body(a: argparse.Namespace) -> tuple[int, dict[str, Any]]:
        if a.kinds is None:
            kinds = list(DEFAULT_SESSION_KINDS)
            # the stereo link probe only when the plan has a stereo take (2 channels: large file)
            if a.project and _plan_has_probe(Path(a.project).resolve(), "stereo_link"):
                kinds.append("stereo_link")
        else:
            kinds = [k.strip() for k in a.kinds.split(",") if k.strip()]
        if not kinds:
            raise WizardError("--kinds is empty")
        for k in kinds:
            if k not in SESSION_KINDS:
                raise WizardError(f"unknown probe kind {k!r}; use {', '.join(SESSION_KINDS)}")
        jobs: list[tuple[Optional[str], Path, Path]] = []
        if a.project:
            project = Path(a.project).resolve()
            base = Path(a.out) if a.out else project / "session_probes"
            modes = _plan_modes(project)
            if modes:
                for m in modes:
                    mp = project / f"reference_model_{_slug(m)}.json"
                    if not mp.exists():
                        raise WizardError(f"no reference model for mode {m!r} ({mp.name}); "
                                          "analyse that mode's reference take first")
                    jobs.append((m, mp, base / _slug(m)))
            else:
                mp = project / "reference_model.json"
                if not mp.exists():
                    raise WizardError("no reference_model.json in the project; analyse the "
                                      "reference take first")
                jobs.append((None, mp, base))
        else:
            if not a.model or not a.out:
                raise WizardError("give --model and --out, or --project")
            mp = Path(a.model)
            if not mp.exists():
                raise WizardError(f"model not found: {mp}")
            jobs.append((None, mp, Path(a.out)))
        results = []
        for mode, mp, out in jobs:
            print(f"session probes{'' if mode is None else ' for mode ' + mode} from {mp}")
            r = make_session_probes(mp, out, int(a.sr), kinds, a.carrier_hz, bits=a.bit_depth,
                                    pilot_db=a.pilot_db)
            r["mode"] = mode
            print(f"wrote {r['library']}")
            results.append(r)
        res = dict(results[0])
        res["libraries"] = [{"mode": r["mode"], "library": r["library"]} for r in results]
        return 0, res
    return _execute(args, "make-session-probes", body)


# ---------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------

def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _round_sig(x: float, sig: int = 3) -> float:
    return float(f"{x:.{sig}g}")


def _logspace(lo: float, hi: float, n: int) -> list[float]:
    if n <= 1 or hi <= lo:
        return [_round_sig(lo)]
    out: list[float] = []
    for i in range(n):
        v = _round_sig(lo * (hi / lo) ** (i / (n - 1)))
        if v not in out:
            out.append(v)
    return out


def _pick(positions: list[float], n: int) -> list[float]:
    """At most n positions spread over the list (first, middle, last for n = 3)."""
    if len(positions) <= n:
        return list(positions)
    idx = sorted({int(i * (len(positions) - 1) / (n - 1) + 0.5) for i in range(n)})
    return [positions[i] for i in idx]


def _close(a: Optional[float], b: Optional[float], rel: float = 1e-6) -> bool:
    return a is not None and b is not None and math.isclose(a, b, rel_tol=rel, abs_tol=1e-12)


def _positions(section: Any, key: str, name: str) -> tuple[list[float], Optional[dict[str, float]]]:
    """(sorted unique fixed positions, continuous range or None) of a questionnaire section."""
    if section is None:
        return [], None
    if not isinstance(section, dict):
        raise WizardError(f"questionnaire.{name} must be an object")
    raw = section.get(key) or []
    if not isinstance(raw, list) or not all(_is_num(v) and v > 0 for v in raw):
        raise WizardError(f"questionnaire.{name}.{key} must be a list of positive numbers")
    fixed = sorted({float(v) for v in raw})
    cont = section.get("continuous")
    if cont is not None:
        if (not isinstance(cont, dict) or not _is_num(cont.get("min")) or not _is_num(cont.get("max"))
                or not 0 < cont["min"] <= cont["max"]):
            raise WizardError(f"questionnaire.{name}.continuous must be "
                              "{\"min\": x, \"max\": y} with 0 < min <= max")
        cont = {"min": float(cont["min"]), "max": float(cont["max"])}
    return fixed, cont


def _questionnaire_channels(v: Any) -> int:
    """1 (mono) or 2 (stereo). A missing value is mono; the older app wrote "mono" / "stereo"."""
    if v is None:
        return 1
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("", "mono", "1"):
            return 1
        if s in ("stereo", "2"):
            return 2
    elif _is_num(v) and v in (1, 2):
        return int(v)
    raise WizardError(f"questionnaire.channels must be 1 (mono) or 2 (stereo) (got {v!r})")


TOPOLOGIES = ("auto", "feedforward", "feedback")
ANALYSIS_VERSION = 2        # take_summary.json stamp. 2 (Revision 10): the main-probe analysis stores the
                            # model of both topologies; older / unstamped take analyses are redone at finalize


def topology_value(v: Any) -> str:
    """A questionnaire ``topology``: auto (default, also missing / null) | feedforward | feedback."""
    if v is None:
        return "auto"
    if isinstance(v, str) and v.strip().lower() in TOPOLOGIES:
        return v.strip().lower()
    raise WizardError(f"questionnaire.topology must be \"auto\", \"feedforward\" or \"feedback\" (got {v!r})")


def _project_topology(project: Path) -> str:
    """The declared topology of a project (``auto`` when project.json or the key is missing)."""
    pj = Path(project) / "project.json"
    if not pj.exists():
        return "auto"
    try:
        q = json.loads(pj.read_text(encoding="utf-8")).get("questionnaire") or {}
    except (ValueError, AttributeError, OSError):
        return "auto"
    return topology_value(q.get("topology")) if isinstance(q, dict) else "auto"


def normalize_questionnaire(q: Any) -> dict[str, Any]:
    """Validate a questionnaire and return a normalised copy. Raises WizardError."""
    if not isinstance(q, dict):
        raise WizardError("questionnaire must be a JSON object")
    rel_sec = q.get("release")
    if not isinstance(rel_sec, dict):
        raise WizardError("questionnaire has no release section: no release behaviour at all")
    fixed, cont = _positions(rel_sec, "fixed_positions_s", "release")
    auto = bool(rel_sec.get("auto"))
    opto = bool(rel_sec.get("opto"))
    # Blank controls mean the unit does not have them. A unit with no release control at
    # all (LA-2A style: only gain and peak reduction) has an inherent, possibly
    # program-dependent release: measure it like an opto unit (main_long + dynamics).
    no_release_control = not (fixed or cont or auto or opto)
    if no_release_control:
        opto = True
    atk_fixed, atk_cont = _positions(q.get("attack"), "positions_ms", "attack")
    rat_fixed, rat_cont = _positions(q.get("ratio"), "positions", "ratio")

    modes_raw = q.get("modes") or []
    if not isinstance(modes_raw, list):
        raise WizardError("questionnaire.modes must be a list")
    modes: list[str] = []
    for m in modes_raw:
        name = m.get("name") if isinstance(m, dict) else m
        if not isinstance(name, str) or not name.strip():
            raise WizardError("questionnaire.modes entries must be non-empty names")
        if name in modes:
            raise WizardError(f"questionnaire.modes lists {name!r} twice")
        modes.append(name)

    opto_only = opto and not (fixed or cont or auto)
    ref = q.get("reference")
    if not isinstance(ref, dict):
        raise WizardError("questionnaire.reference is missing")
    # Blank controls mean the unit does not have them: treat 0, "" and "none" like a missing key.
    ref = {k: v for k, v in ref.items()
           if not (v is None or (_is_num(v) and v == 0)
                   or (isinstance(v, str) and v.strip().lower() in ("", "none", "n/a", "-")))}
    if not ref and not opto_only:
        raise WizardError("questionnaire.reference is empty: give the reference attack, "
                          "release and ratio")
    rel = ref.get("release")
    if rel is None:
        if opto_only:
            rel = "opto"
        elif auto and not (fixed or cont or opto):
            rel = "auto"
        else:
            raise WizardError("questionnaire.reference.release is missing (a number in seconds, "
                              "\"auto\" or \"opto\")")
    if rel == "auto":
        if not auto:
            raise WizardError("reference.release is \"auto\" but release.auto is false")
        behaviour, rel_s = "auto", None
    elif rel == "opto":
        if not opto:
            raise WizardError("reference.release is \"opto\" but release.opto is false")
        behaviour, rel_s = "opto", None
    elif _is_num(rel) and rel > 0:
        behaviour, rel_s = "fixed", float(rel)
    else:
        raise WizardError("questionnaire.reference.release must be a positive number of "
                          f"seconds, \"auto\" or \"opto\" (got {rel!r})")
    ref_atk = ref.get("attack_ms")
    if ref_atk is not None and not (_is_num(ref_atk) and ref_atk > 0):
        raise WizardError("questionnaire.reference.attack_ms must be a positive number")
    if (atk_fixed or atk_cont) and ref_atk is None:
        raise WizardError("the unit has an attack control but questionnaire.reference.attack_ms "
                          "is missing: give the attack setting used for the reference take")
    ref_ratio = ref.get("ratio")
    if ref_ratio is not None and not (_is_num(ref_ratio) and ref_ratio > 0):
        raise WizardError("questionnaire.reference.ratio must be a positive number")

    channels = _questionnaire_channels(q.get("channels"))
    size = q.get("plan_size", "full")
    if size not in ("quick", "full"):
        raise WizardError(f"questionnaire.plan_size must be \"quick\" or \"full\" (got {size!r})")
    optional = q.get("optional") or {}
    if not isinstance(optional, dict):
        raise WizardError("questionnaire.optional must be an object")
    unit = q.get("unit") if isinstance(q.get("unit"), dict) else {}
    return {
        "unit_name": str(unit.get("name") or ""),
        "release": {"fixed": fixed, "continuous": cont, "auto": auto, "opto": opto,
                    "no_control": no_release_control},
        "attack": {"fixed": atk_fixed, "continuous": atk_cont},
        "ratio": {"fixed": rat_fixed, "continuous": rat_cont},
        "modes": modes,
        "channels": channels,
        "reference": {"behaviour": behaviour, "release_s": rel_s,
                      "attack_ms": None if ref_atk is None else float(ref_atk),
                      "ratio": None if ref_ratio is None else float(ref_ratio)},
        "optional": {k: bool(optional.get(k, False))
                     for k in ("attack_sweep", "distortion", "cross_check", "dynamics_on_fixed")},
        "plan_size": size,
        # analysis only: never read by build_plan, so it cannot change the plan or its signature
        "topology": topology_value(q.get("topology")),
    }


@lru_cache(maxsize=32)
def _estimate_duration(kind: str, sr: int) -> float:
    """Duration (s) of a probe with markers, built in memory (cheap: well under a second)."""
    from .markers import add_markers
    if kind in ("main", "main_long"):
        from .signals import build_probe
        cfg = main_config(sr) if kind == "main" else main_long_config(sr)
        audio, man = build_probe(cfg)
    elif kind == "dynamics":
        from .dynamics_probe import build_dynamics_probe
        audio, man = build_dynamics_probe(dynamics_config(sr), None)
    elif kind == "screen":
        from .memory_screen import build_screen_probe
        audio, man = build_screen_probe(sr, CAL_LEVEL_DB)
    else:
        from .model import CompressorParams
        nominal = CompressorParams(threshold_db=-20.0, ratio=4.0, attack_ms=1.0, release_ms=100.0)
        if kind == "attack":
            from .attack_probe import AttackConfig, build_attack_probe
            audio, man = build_attack_probe(nominal, AttackConfig(sample_rate=sr))
        elif kind == "distortion":
            from .distortion_probe import DistortionConfig, build_distortion_probe
            audio, man = build_distortion_probe(nominal, DistortionConfig(sample_rate=sr))
        elif kind == "hysteresis":
            from .hysteresis_probe import HysteresisConfig, build_hysteresis_probe
            return float(build_hysteresis_probe(nominal, HysteresisConfig(sample_rate=sr), markers=True)[1]["duration"])
        elif kind == "detector":
            from .detector_probe import DetectorConfig, build_detector_probe
            return float(build_detector_probe(nominal, DetectorConfig(sample_rate=sr), markers=True)[1]["duration"])
        elif kind == "stereo_link":
            from .stereo_link_probe import StereoLinkConfig, build_stereo_link_probe
            return float(build_stereo_link_probe(nominal, StereoLinkConfig(sample_rate=sr), markers=True)[1]["duration"])
        else:
            raise WizardError(f"unknown probe kind {kind!r}")
    return float(add_markers(audio, man, sr)[1]["duration"])


def _fmt(x: float) -> str:
    return f"{x:g}"


def _instructions(settings: dict[str, Any], mode: Optional[str], note: str = "") -> str:
    parts = []
    if mode:
        parts.append(f"Select MODE {mode}.")
    knobs = []
    beh = settings.get("release_behaviour")
    if beh == "fixed" and settings.get("release_s") is not None:
        knobs.append(f"RELEASE to {_fmt(settings['release_s'])} s")
    elif beh == "auto":
        knobs.append("RELEASE to AUTO")
    if settings.get("attack_ms") is not None:
        knobs.append(f"ATTACK to {_fmt(settings['attack_ms'])} ms")
    if settings.get("ratio") is not None:
        knobs.append(f"RATIO {_fmt(settings['ratio'])}:1")
    if knobs:
        parts.append("Set " + ", ".join(knobs) + ".")
    if beh == "opto":
        parts.append("The unit has no release control (optical or program-dependent release).")
    if settings.get("compressor") == "out":
        parts.append("Switch the COMPRESSOR OUT (bypass); change nothing else.")
    elif note:
        parts.append(note)
    parts.append("Leave THRESHOLD / PEAK REDUCTION / INPUT as calibrated.")
    return " ".join(parts)


def _cost(a: dict[str, Any], b: dict[str, Any]) -> tuple[int, float]:
    """Knob changes (count, then travel in log units) between two settings."""
    def rel(s):
        return (s.get("release_behaviour"), s.get("release_s"))
    n = 0
    if rel(a) != rel(b):
        n += 1
    for k in ("attack_ms", "ratio", "compressor", "mode"):
        if a.get(k) != b.get(k):
            n += 1
    travel = 3.0 if a.get("release_behaviour") != b.get("release_behaviour") else 0.0
    for k in ("attack_ms", "ratio", "release_s"):
        x, y = a.get(k), b.get(k)
        if x and y:
            travel += abs(math.log(x / y))
    return n, travel


def _order_groups(groups: list[list[dict[str, Any]]], start: Optional[dict[str, Any]]
                  ) -> list[dict[str, Any]]:
    """Order groups of takes to keep knob changes small.

    Each group is a list of takes that differ in one knob (a sweep, sorted by that
    knob) or a fixed sequence (dist_in, dist_out; a one-take group is trivially
    fixed). The next group is the one whose nearest end needs the fewest knob
    changes from the current setting (ties: creation order); a sweep starts at
    its nearer end."""
    left = [g for g in groups if g]
    out: list[dict[str, Any]] = []
    cur = start
    while left:
        def best(g: list[dict[str, Any]]) -> tuple[tuple[int, float], bool]:
            if cur is None:
                return (0, 0.0), False
            fwd = _cost(cur, g[0]["settings"])
            if len(g) > 1 and g[0].get("_sweep"):
                rev = _cost(cur, g[-1]["settings"])
                if rev < fwd:
                    return rev, True
            return fwd, False
        g = min(left, key=lambda x: (best(x)[0], left.index(x)))
        left.remove(g)
        out += list(reversed(g)) if best(g)[1] else g
        cur = out[-1]["settings"]
    return out


NO_MEMORY_PURPOSE = "no memory detected - tick to measure anyway"
MEMORY_VERDICTS = ("memory", "inconclusive")


def _plan_mode(nq: dict[str, Any], mode: Optional[str], tag: str,
               verdicts: Optional[dict[str, Any]] = None,
               stereo_io: bool = False) -> tuple[list, list, list]:
    """(screen takes, phase-1 groups, phase-2 groups) for one mode. A group is a list of
    takes (a sweep sorted by its knob, or a fixed sequence); the reference take is
    returned as the first phase-1 group. Internal keys start with an underscore.

    ``verdicts`` maps screen take ids to their analysed verdict summary; without one for a
    behaviour the plan keeps the questionnaire-only behaviour (dynamics required)."""
    verdicts = verdicts or {}
    rel, atk, rat = nq["release"], nq["attack"], nq["ratio"]
    ref, opt, quick = nq["reference"], nq["optional"], nq["plan_size"] == "quick"
    behaviour = ref["behaviour"]

    def base(**over: Any) -> dict[str, Any]:
        s: dict[str, Any] = {"release_behaviour": behaviour}
        if ref["release_s"] is not None:
            s["release_s"] = ref["release_s"]
        if ref["attack_ms"] is not None:
            s["attack_ms"] = ref["attack_ms"]
        if ref["ratio"] is not None:
            s["ratio"] = ref["ratio"]
        s["compressor"] = "in"
        s.update(over)
        for k in [k for k, v in s.items() if v is None]:
            del s[k]
        if s.get("release_behaviour") != "fixed":
            s.pop("release_s", None)
        if mode:
            s["mode"] = mode
        return s

    def take(key: str, phase: int, probe: str, settings: dict[str, Any], purpose: str,
             reference: bool = False, optional: bool = False, note: str = "",
             **extra: Any) -> dict[str, Any]:
        return {"id": key + tag, "_key": key, "phase": phase, "probe": probe, "mode": mode,
                "reference": reference, "optional": optional, "default_selected": True,
                "sets_threshold": False,
                "settings": settings,
                "purpose": purpose, "instructions": _instructions(settings, mode, note),
                **extra}

    def verdict_for(beh: str) -> Optional[str]:
        """Screen verdict for a release behaviour, None when it was not screened (yet)."""
        v = (verdicts.get("screen" + tag) if beh == behaviour else
             verdicts.get("screen_auto" + tag) if beh == "auto" else None)
        return (v or {}).get("verdict")

    def dyn_take(key: str, beh: str, settings: dict[str, Any], purpose: str) -> dict[str, Any]:
        if verdict_for(beh) == "none":
            # optional only because the screen found no memory: the app unticks it by default
            return take(key, 2, "dynamics", settings, NO_MEMORY_PURPOSE, optional=True,
                        default_selected=False)
        return take(key, 2, "dynamics", settings, purpose)

    screens = [take("screen", 1, "screen", base(), "release memory screen")]
    if rel["auto"] and behaviour != "auto":
        screens.append(take("screen_auto", 1, "screen", base(release_behaviour="auto"),
                            "release memory screen, auto"))
    opto_main = behaviour == "opto" and not rel["fixed"]
    ref_verdict = verdict_for(behaviour)
    if ref_verdict is None:
        ref_probe = "main_long" if opto_main else "main"
    else:
        ref_probe = "main_long" if ref_verdict in MEMORY_VERDICTS else "main"
    ref_take = take("ref", 1, ref_probe, base(), "reference setting", reference=True)
    p1: list[list[dict[str, Any]]] = []
    p2: list[list[dict[str, Any]]] = []

    # release positions (main probe, everything else at the reference)
    # (continuous positions within 10 % of the reference snap to it, i.e. are dropped)
    rel_positions = [(x, 0.02) for x in rel["fixed"]]
    if rel["continuous"]:
        n = 3 if quick else 5
        rel_positions += [(x, 0.10) for x in
                          _logspace(rel["continuous"]["min"], rel["continuous"]["max"], n)]
    seen: list[float] = []
    g_rel: list[dict[str, Any]] = []
    for x, tol in sorted(rel_positions):
        if (behaviour == "fixed" and _close(x, ref["release_s"], tol)) or \
                any(_close(x, s, tol) for s in seen):
            continue
        seen.append(x)
        g_rel.append(take(f"rel_{_fmt(x)}", 1, "main",
                          base(release_behaviour="fixed", release_s=x),
                          f"release position {_fmt(x)} s", _sweep=True))
    p1.append(g_rel)
    if rel["auto"] and behaviour != "auto":
        p1.append([take("auto", 1, "main", base(release_behaviour="auto"),
                        "auto release (main probe)")])
    # ratio positions
    ratios = [(x, 0.02) for x in rat["fixed"]]
    if rat["continuous"]:
        ratios += [(x, 0.10) for x in _logspace(rat["continuous"]["min"],
                                                rat["continuous"]["max"], 3 if quick else 5)]
    seen_r: list[float] = []
    g_rat: list[dict[str, Any]] = []
    for x, tol in sorted(ratios):
        if _close(x, ref["ratio"], tol) or any(_close(x, s, tol) for s in seen_r):
            continue
        seen_r.append(x)
        g_rat.append(take(f"ratio_{_fmt(x)}", 1, "main", base(ratio=x),
                          f"ratio position {_fmt(x)}:1", _sweep=True))
    p1.append(g_rat)

    # attack position list (used by the sweep and the cross-check)
    has_attack = bool(atk["fixed"] or atk["continuous"])
    if atk["fixed"]:
        atk_all = list(atk["fixed"])
    elif atk["continuous"]:
        atk_all = _logspace(atk["continuous"]["min"], atk["continuous"]["max"], 6)
    else:
        atk_all = []

    # cross-check: middle attack and middle release
    if opt["cross_check"] and has_attack and (rel["fixed"] or rel["continuous"]):
        if rel["fixed"]:
            mid_rel = rel["fixed"][len(rel["fixed"]) // 2]
        else:
            mid_rel = _round_sig(math.sqrt(rel["continuous"]["min"] * rel["continuous"]["max"]))
        mid_atk = atk_all[len(atk_all) // 2] if atk["fixed"] else \
            _round_sig(math.sqrt(atk["continuous"]["min"] * atk["continuous"]["max"]))
        if not atk["fixed"] and _close(mid_atk, ref["attack_ms"], 0.10):
            mid_atk = ref["attack_ms"]
        if not rel["fixed"] and behaviour == "fixed" and _close(mid_rel, ref["release_s"], 0.10):
            mid_rel = ref["release_s"]
        xs = base(release_behaviour="fixed", release_s=mid_rel, attack_ms=mid_atk)
        existing = [ref_take["settings"]] + [t["settings"] for g in p1 for t in g]
        if xs not in existing:      # skip when it repeats the reference or a release take
            p1.append([take("xcheck", 1, "main", xs,
                            "cross-check at the middle attack and release", optional=True)])

    # phase 2: dynamics
    if rel["auto"]:
        p2.append([dyn_take("dyn_auto", "auto", base(release_behaviour="auto"),
                            "release memory (dynamics probe), auto")])
    if rel["opto"]:
        p2.append([dyn_take("dyn_opto", "opto", base(release_behaviour="opto"),
                            "release memory (dynamics probe), opto")])
    dyn_fixed_ids: list[str] = []
    if behaviour == "fixed" and ref["release_s"] is not None and ref_verdict in MEMORY_VERDICTS:
        # a fixed reference with memory (programme-dependent release on a "fixed" knob):
        # required whatever dynamics_on_fixed says
        rs = ref["release_s"]
        dyn_fixed_ids.append(f"dyn_r{_fmt(rs)}")
        p2.append([take(f"dyn_r{_fmt(rs)}", 2, "dynamics", base(),
                        f"release memory (dynamics probe), fixed {_fmt(rs)} s")])
    if opt["dynamics_on_fixed"] and (rel["fixed"] or rel["continuous"]):
        longest = rel["fixed"][-1] if rel["fixed"] else rel["continuous"]["max"]
        if f"dyn_r{_fmt(longest)}" not in dyn_fixed_ids:
            p2.append([take(f"dyn_r{_fmt(longest)}", 2, "dynamics",
                            base(release_behaviour="fixed", release_s=longest),
                            f"release memory (dynamics probe), fixed {_fmt(longest)} s",
                            optional=True)])
    # phase 2: attack sweep
    if opt["attack_sweep"] and has_attack:
        if rel["fixed"]:
            a_beh, a_rel = "fixed", rel["fixed"][0]
        elif rel["continuous"]:
            a_beh, a_rel = "fixed", rel["continuous"]["min"]
        elif rel["auto"]:
            a_beh, a_rel = "auto", None
        else:
            a_beh, a_rel = "opto", None
        if atk["fixed"]:
            a_pos = _pick(atk["fixed"], 3) if quick else list(atk["fixed"])
        else:
            a_pos = _logspace(atk["continuous"]["min"], atk["continuous"]["max"], 3 if quick else 6)
            a_pos = [ref["attack_ms"] if _close(x, ref["attack_ms"], 0.10) else x for x in a_pos]
            a_pos = sorted(set(a_pos))
        p2.append([take(f"atk_{_fmt(x)}", 2, "attack",
                        base(release_behaviour=a_beh, release_s=a_rel, attack_ms=x),
                        f"attack position {_fmt(x)} ms", optional=True, _sweep=True)
                   for x in sorted(a_pos)])
    # phase 2: distortion
    if opt["distortion"]:
        p2.append([take("dist_in", 2, "distortion", base(), "distortion, compressor in",
                        optional=True),
                   take("dist_out", 2, "distortion", base(compressor="out"),
                        "distortion, compressor out (bypass reference)", optional=True)])
    # phase 2: Revision 8 (all at the reference setting; planned from the reference model)
    p2.append([take("hyst", 2, "hysteresis", base(),
                    "hysteresis: 1 kHz staircase up and down at two dwell times", optional=True)])
    p2.append([take("det", 2, "detector", base(),
                    "detector response: 1 kHz carrier modulated 0.3 to 100 Hz", optional=True)])
    if nq.get("channels", 1) == 2 and stereo_io:
        p2.append([take("stereo", 2, "stereo_link", base(),
                        "stereo link: channel B stepped against channel A (two channels)", optional=True,
                        note="Patch both channels (L and R in and out); leave any stereo link or "
                             "dual-mono switch as you normally use the unit.")])
    return screens, [[ref_take]] + p1, p2


def build_plan(nq: dict[str, Any], library: Optional[dict[str, Any]], sr: int,
               verdicts: Optional[dict[str, Any]] = None,
               keep: Optional[dict[str, dict[str, Any]]] = None,
               stereo_io: bool = False) -> dict[str, Any]:
    """The take list. ``verdicts``: screen take id -> {verdict, duration_ratio, history_ratio,
    residual_diff_db} for the screens already analysed (changes the reference probe and
    whether the dynamics takes are required). ``keep``: previous plan entries of done takes;
    one is carried over (re-indexed only) when the new entry has the same settings and mode.
    ``stereo_io``: the source can play and record two channels (a plugin with a stereo main bus,
    or hardware with a second output / input pair); the stereo link take is planned only when the
    questionnaire says ``channels`` 2 and this is true."""
    modes: list[Optional[str]] = list(nq["modes"]) or [None]
    tags = {m: ("" if m is None else "_" + _slug(m)) for m in modes}
    if len(set(tags.values())) != len(tags):
        raise WizardError("two mode names give the same short id; rename one of them")
    lib_probes = (library or {}).get("probes", {})
    verdicts = verdicts or {}

    def duration(kind: str) -> float:
        if kind in ("main", "main_long", "screen") and kind in lib_probes:
            return float(lib_probes[kind]["duration_s"])
        return _estimate_duration(kind, int(sr))

    all_screens: list[dict[str, Any]] = []
    phase1: list[dict[str, Any]] = []
    phase2: list[dict[str, Any]] = []
    for m in modes:
        screens, g1, g2 = _plan_mode(nq, m, tags[m], verdicts, stereo_io)
        first = g1[0][0]
        ordered = [first] + _order_groups(g1[1:], first["settings"])
        all_screens += screens
        phase1 += ordered
        phase2 += _order_groups(g2, ordered[-1]["settings"])
    takes = all_screens + phase1 + phase2
    ids = [t["id"] for t in takes]
    if len(set(ids)) != len(ids):
        raise WizardError("internal error: duplicate take ids in the plan")
    for t in takes:     # the first take of each mode (its screen) sets that mode's threshold
        if t["_key"] == "screen":
            t["sets_threshold"] = True
    rows: list[dict[str, Any]] = []
    for t in takes:
        est = round(duration(t["probe"]), 1)
        row = {"index": 0}
        row.update({k: v for k, v in t.items() if not k.startswith("_")})
        row["est_duration_s"] = est
        rows.append(row)
    keep = keep or {}
    for i, row in enumerate(rows):
        # A done take keeps its previous entry (probe, optional, purpose, instructions) only
        # when its settings and mode are unchanged. A changed setting is emitted as new, so the
        # app sees the mismatch and offers a retake. Done takes the plan no longer has are dropped.
        old = keep.get(row["id"])
        if old and old.get("settings") == row["settings"] and old.get("mode") == row["mode"]:
            rows[i] = dict(old)
    out_takes = []
    for i, row in enumerate(rows, 1):
        r = dict(row)
        r["index"] = i
        out_takes.append({"index": i, **{k: v for k, v in r.items() if k != "index"}})
    total = sum(float(t["est_duration_s"]) for t in out_takes)
    screen_ids = [t["id"] for t in out_takes if t["probe"] == "screen"]
    return {"version": 1, "sample_rate": int(sr), "plan_size": nq["plan_size"],
            "channels": nq.get("channels", 1), "stereo_io": bool(stereo_io),
            "takes": out_takes, "est_total_s": round(total, 1),
            "replan_after": screen_ids,
            "screen_verdicts": {k: {f: v.get(f) for f in ("verdict", "duration_ratio",
                                                         "history_ratio", "residual_diff_db")}
                                for k, v in verdicts.items() if k in screen_ids}}


def _settings_text(s: dict[str, Any]) -> str:
    bits = []
    beh = s.get("release_behaviour")
    bits.append(f"rel {_fmt(s['release_s'])}s" if beh == "fixed" and "release_s" in s else f"rel {beh}")
    if "attack_ms" in s:
        bits.append(f"atk {_fmt(s['attack_ms'])}ms")
    if "ratio" in s:
        bits.append(f"ratio {_fmt(s['ratio'])}")
    if s.get("compressor") == "out":
        bits.append("COMP OUT")
    if s.get("mode"):
        bits.append(f"mode {s['mode']}")
    return ", ".join(bits)


def plan_table(plan: dict[str, Any]) -> str:
    rows = [("#", "id", "ph", "probe", "settings", "est s")]
    for t in plan["takes"]:
        rows.append((str(t["index"]), t["id"], str(t["phase"]), t["probe"],
                     _settings_text(t["settings"]), f"{t['est_duration_s']:.0f}"))
    w = [max(len(r[i]) for r in rows) for i in range(6)]
    lines = ["  ".join(c.ljust(w[i]) if i in (1, 3, 4) else c.rjust(w[i])
                       for i, c in enumerate(r)) for r in rows]
    lines.append(f"total {plan['est_total_s']:.0f} s ({plan['est_total_s'] / 60:.1f} min), "
                 f"{len(plan['takes'])} takes, plan size {plan['plan_size']}")
    return "\n".join(lines)


def _screen_ids(nq: dict[str, Any]) -> list[str]:
    tags = ["" if m is None else "_" + _slug(m) for m in (list(nq["modes"]) or [None])]
    return [k + t for t in tags for k in ("screen", "screen_auto")]


def _project_verdicts(project: Path, nq: dict[str, Any]) -> dict[str, Any]:
    """Verdicts of screen takes that are done in project.json and analysed ok
    (takes/NN_<id>/analysis/memory_screen.json + take_summary.json ok)."""
    from .memory_screen import load_screen_summary
    out: dict[str, Any] = {}
    statuses: dict[str, Any] = {}
    pj = project / "project.json"
    if pj.exists():
        try:
            statuses = json.loads(pj.read_text(encoding="utf-8")).get("takes") or {}
        except (ValueError, AttributeError):
            statuses = {}
    for tid in _screen_ids(nq):
        st = statuses.get(tid)
        if pj.exists() and not (isinstance(st, dict) and st.get("status") == "done"):
            continue        # only a take that the app marked done counts
        v = load_screen_summary(project, tid)
        if v is not None:
            out[tid] = v
    return out


def _done_entries(project: Path, previous: Path) -> dict[str, dict[str, Any]]:
    """Plan entries (from the previous plan.json) of takes whose project.json status is done."""
    pj, prev = project / "project.json", Path(previous)
    if not pj.exists() or not prev.exists():
        return {}
    try:
        statuses = (json.loads(pj.read_text(encoding="utf-8")).get("takes") or {})
        old = json.loads(prev.read_text(encoding="utf-8")).get("takes") or []
    except (ValueError, AttributeError):
        return {}
    done = {k for k, v in statuses.items() if isinstance(v, dict) and v.get("status") == "done"}
    return {t["id"]: t for t in old if isinstance(t, dict) and t.get("id") in done}


def cmd_plan(args: argparse.Namespace) -> int:
    def body(a: argparse.Namespace) -> tuple[int, dict[str, Any]]:
        data = _read_json(a.questionnaire)
        project: Optional[Path] = None
        if isinstance(data, dict) and "questionnaire" in data:
            q = data["questionnaire"]
            project = Path(a.questionnaire).resolve().parent
        elif isinstance(data, dict) and ("release" in data or "reference" in data):
            q = data
        else:
            raise WizardError(f"{a.questionnaire}: no questionnaire found (expected a "
                              "questionnaire or a project.json with a \"questionnaire\" key)")
        nq = normalize_questionnaire(q)
        lib = load_library(a.library) if a.library else None
        sr = int(lib["sample_rate"]) if lib else int(a.sr)
        verdicts: dict[str, Any] = {}
        keep: dict[str, dict[str, Any]] = {}
        if project is not None:
            verdicts = _project_verdicts(project, nq)
            prev = Path(a.out) if Path(a.out).exists() else project / "plan.json"
            keep = _done_entries(project, prev)
        if a.stereo_io is not None:
            stereo_io = a.stereo_io.strip().lower() in ("1", "true", "yes", "on")
        else:       # the app writes "stereo_io" into project.json (AppContext::stereoIo, written by runPlan)
            stereo_io = bool(data.get("stereo_io")) if isinstance(data, dict) else False
        plan = build_plan(nq, lib, sr, verdicts, keep, stereo_io)
        _write_json(a.out, plan)
        print(plan_table(plan))
        if verdicts:
            print("screen verdicts: " + ", ".join(f"{k} {v['verdict']}" for k, v in verdicts.items()))
        print(f"wrote {a.out}")
        return 0, {"plan": str(a.out), "n_takes": len(plan["takes"]),
                   "est_total_s": plan["est_total_s"], "sample_rate": sr,
                   "take_ids": [t["id"] for t in plan["takes"]],
                   "replan_after": plan["replan_after"],
                   "screen_verdicts": plan["screen_verdicts"]}
    return _execute(args, "plan", body)


# ---------------------------------------------------------------------------
# calibration analysis
# ---------------------------------------------------------------------------

def _tone_region(played: np.ndarray, man: dict[str, Any], sr: int) -> tuple[float, float]:
    """(start s, duration s) of the tone in the played file."""
    c = man.get("calibration")
    if c:
        return float(c["tone_start"]), float(c["tone_duration"])
    seg = next((s for s in man.get("segments", []) if s.get("kind") == "content"), None)
    a = int(round(float(seg["start"]) * sr)) if seg else 0
    b = a + int(round(float(seg["duration"]) * sr)) if seg else played.size
    idx = np.flatnonzero(np.abs(played[a:b]) > 1e-4)
    if idx.size == 0:
        raise WizardError("the played file has no tone to measure")
    return (a + int(idx[0])) / sr, (int(idx[-1]) - int(idx[0]) + 1) / sr


def calibration_verdict(gr_db: float) -> tuple[str, list[str]]:
    lo, hi = GR_OK
    wlo, whi = GR_WARN
    if lo <= gr_db <= hi:
        return "ok", []
    if wlo <= gr_db < lo:
        return "warn", [f"gain reduction {gr_db:.1f} dB is low (target {lo:g}-{hi:g} dB)"]
    if hi < gr_db <= whi:
        return "warn", [f"gain reduction {gr_db:.1f} dB is high (target {lo:g}-{hi:g} dB)"]
    if gr_db < wlo:
        return "fail", [f"gain reduction {gr_db:.1f} dB is below {wlo:g} dB: the unit is barely "
                        "compressing the reference tone"]
    return "fail", [f"gain reduction {gr_db:.1f} dB is above {whi:g} dB: the unit is "
                    "compressing too hard"]


def suggest_threshold_change(gr_db: float) -> float:
    """Approximate threshold move (dB) to land on 10 dB GR, rounded to 0.5. Negative =
    lower the threshold (or raise the input)."""
    v = -(GR_TARGET_DB - gr_db) / GR_PER_DB_THRESHOLD
    r = round(v * 2.0) / 2.0
    return 0.0 if r == 0 else float(r)


def _suggestion_text(verdict: str, gr_db: float, change: float) -> str:
    if verdict == "ok":
        return f"GR {gr_db:.1f} dB is in the good range; no change needed."
    if change < 0:
        return (f"Approximate: lower the threshold by about {abs(change):g} dB "
                f"(or raise the input level by about {abs(change):g} dB) to get near "
                f"{GR_TARGET_DB:g} dB of gain reduction.")
    if change > 0:
        return (f"Approximate: raise the threshold by about {change:g} dB "
                f"(or lower the input level by about {change:g} dB) to get near "
                f"{GR_TARGET_DB:g} dB of gain reduction.")
    return "No threshold change suggested."


def analyze_calibration(played_path: Path | str, recorded_path: Path | str,
                        manifest_path: Optional[Path | str] = None,
                        loop_path: Optional[Path | str] = None,
                        channel: int = 0) -> dict[str, Any]:
    from .markers import find_markers
    played, sr = read_wav(played_path)
    rec, sr2 = read_wav(recorded_path)
    if sr != sr2:
        raise WizardError(f"sample rate mismatch: played {sr} Hz, recorded {sr2} Hz")
    mp = Path(manifest_path) if manifest_path else Path(played_path).with_name("calibration.json")
    man = _read_json(mp)
    if not 0 <= channel < rec.shape[1]:
        raise WizardError(f"channel {channel} not in the recording")
    loop_gain = 0.0
    if loop_path:
        lg = _read_json(loop_path).get("loop_gain_db")
        loop_gain = float(lg) if _is_num(lg) else 0.0
    ply = played[:, 0].astype(np.float64)
    r = rec[:, channel].astype(np.float64)

    res: dict[str, Any] = {"version": 1, "gr_db": None, "recorded_rms_db": None,
                           "played_rms_db": None, "loop_gain_db": round(loop_gain, 3),
                           "latency_samples": None, "verdict": "fail", "reasons": [],
                           "suggest_threshold_change_db": None, "suggestion": ""}
    m = find_markers(rec, man, sr, channel=channel)
    if not m["found"]:
        res["reasons"] = ["markers not found; check the routing, level and that the "
                          "calibration tone was played"] + [str(w) for w in m.get("warnings", [])]
        res["suggestion"] = "Check the connection and levels, then try again."
        return res
    lat = int(round(0.5 * (float(m["latency_start_samples"]) + float(m["latency_end_samples"]))))
    res["latency_samples"] = lat
    t0, td = _tone_region(ply, man, sr)
    b = int(round((t0 + td - CAL_TAIL_GUARD_S) * sr))
    a = max(int(round(t0 * sr)), b - int(round(CAL_MEASURE_S * sr)))
    pa = ply[a:b]
    ra, rb = a + lat, b + lat
    rw = np.zeros(pa.size)
    lo, hi = max(ra, 0), min(rb, r.size)
    if hi > lo:
        rw[lo - ra:hi - ra] = r[lo:hi]
    played_rms, rec_rms = _db(_rms(pa)), _db(_rms(rw))
    gr = played_rms + loop_gain - rec_rms
    res["played_rms_db"] = round(played_rms, 3)
    res["recorded_rms_db"] = round(rec_rms, 3)
    res["gr_db"] = round(gr, 3)
    verdict, reasons = calibration_verdict(gr)
    res["verdict"], res["reasons"] = verdict, reasons
    if rec_rms < -90.0:
        res["verdict"], res["reasons"] = "fail", ["no signal in the recording of the tone"]
        res["suggestion"] = "Check routing / level: no tone was recorded."
        return res
    if np.max(np.abs(r)) >= 0.999:
        res["verdict"] = "fail"
        res["reasons"] = reasons + ["recording reaches full scale (clipping)"]
        res["suggestion"] = ("Reduce the level: the recording clips (lower the interface "
                             "input gain or the unit's output).")
        return res
    change = suggest_threshold_change(gr)
    res["suggest_threshold_change_db"] = change
    res["suggestion"] = _suggestion_text(verdict, gr, change)
    return res


def cmd_analyze_calibration(args: argparse.Namespace) -> int:
    def body(a: argparse.Namespace) -> tuple[int, dict[str, Any]]:
        res = analyze_calibration(a.played, a.recorded, a.manifest, a.loop, a.channel)
        _write_json(a.out, res)
        gr = res["gr_db"]
        print(f"calibration {res['verdict']}: GR "
              f"{'n/a' if gr is None else f'{gr:.1f} dB'}, recorded {res['recorded_rms_db']} dBFS, "
              f"loop gain {res['loop_gain_db']} dB, latency {res['latency_samples']} samples")
        for r in res["reasons"]:
            print(f"  {r}")
        if res["suggestion"]:
            print(f"  {res['suggestion']}")
        print(f"wrote {a.out}")
        return (2 if res["verdict"] == "fail" else 0), {"result": str(a.out), **res}
    return _execute(args, "analyze-calibration", body)


# ---------------------------------------------------------------------------
# project helpers, analyze-take, finalize
# ---------------------------------------------------------------------------

def _take_dirs(project: Path) -> list[Path]:
    root = project / "takes"
    if not root.is_dir():
        return []
    return sorted(d for d in root.iterdir() if d.is_dir() and (d / "take.json").exists())


def _take_settings(take_dir: Path, tj: dict[str, Any]) -> dict[str, Any]:
    s: dict[str, Any] = {}
    sj = take_dir / "settings.json"
    if sj.exists():
        try:
            v = json.loads(sj.read_text(encoding="utf-8"))
            if isinstance(v, dict):
                s.update(v)
        except ValueError:
            pass
    if isinstance(tj.get("settings"), dict):
        s.update(tj["settings"])
    return s


def _take_mode(take_dir: Path, tj: dict[str, Any]) -> Optional[str]:
    m = tj.get("mode") or _take_settings(take_dir, tj).get("mode")
    return str(m) if m else None


def _plan_reference_ids(project: Path) -> set[str]:
    p = project / "plan.json"
    if not p.exists():
        return set()
    try:
        return {t["id"] for t in json.loads(p.read_text(encoding="utf-8")).get("takes", [])
                if t.get("reference")}
    except (ValueError, KeyError, AttributeError):
        return set()


def _is_reference(project: Path, tj: dict[str, Any]) -> bool:
    if "reference" in tj:
        return bool(tj["reference"])
    tid = str(tj.get("id", ""))
    return tid in _plan_reference_ids(project) or tid == "ref" or tid.startswith("ref_")


def _reference_takes(project: Path) -> list[tuple[Path, dict[str, Any]]]:
    out = []
    for d in _take_dirs(project):
        tj = _read_json(d / "take.json")
        if tj.get("probe") in ("main", "main_long") and _is_reference(project, tj):
            out.append((d, tj))
    return out


def _reference_model_for(project: Path, mode: Optional[str]) -> Optional[Path]:
    if mode:
        p = project / f"reference_model_{_slug(mode)}.json"
        if p.exists():
            return p
    p = project / "reference_model.json"
    return p if p.exists() else None


def _settings_used(take_dir: Path, tj: dict[str, Any], adir: Path) -> tuple[Optional[Path], dict[str, Any]]:
    """Write analysis/settings_used.json (settings plus release_ms / release label)."""
    s = _take_settings(take_dir, tj)
    if not s:
        return None, s
    used = dict(s)
    rs = s.get("release_s")
    if _is_num(rs) and rs > 0:
        used.setdefault("release_ms", float(rs) * 1000.0)
        used.setdefault("release", f"{rs:g} s")
    return _write_json(adir / "settings_used.json", used), s


def _marker_info(mk: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    if not mk:
        return None
    return {"found": bool(mk.get("found")), "latency_samples": mk.get("latency_start_samples"),
            "drift_ppm": mk.get("drift_ppm"), "confidence": mk.get("confidence")}


def _fields_main(res: dict[str, Any]) -> dict[str, Any]:
    s = res["summary"]
    return {"threshold_db": s.get("threshold_db"), "ratio": s.get("ratio"),
            "knee_db": s.get("knee_db"), "attack_ms": s.get("attack_ms"),
            "release_ms": s.get("release_ms"), "release_mode": s.get("release_mode"),
            "detector": s.get("detector"), "validation_gr_rmse_db": s.get("validation_gr_rmse_db")}


def _fields_dynamics(res: dict[str, Any]) -> dict[str, Any]:
    cells = res.get("cells", [])
    fp = res.get("fingerprints", {})
    peaks = [c["peak_gr_db"] for c in cells if _is_num(c.get("peak_gr_db"))]
    bursts = [c for c in cells if _is_num(c.get("burst_duration_s")) and _is_num(c.get("t90_ms"))]
    out: dict[str, Any] = {"cells": len(cells), "max_peak_gr_db": max(peaks) if peaks else None}
    if bursts:
        short = min(bursts, key=lambda c: c["burst_duration_s"])
        long_ = max(bursts, key=lambda c: c["burst_duration_s"])
        out["t90_ms_short_burst"] = short["t90_ms"]
        out["t90_ms_long_burst"] = long_["t90_ms"]
        out["short_burst_s"] = short["burst_duration_s"]
        out["long_burst_s"] = long_["burst_duration_s"]
    out["incomplete_recovery_cells"] = len(fp.get("incomplete_recovery", []))
    out["memory_flag_cells"] = len(fp.get("memory_flags", []))
    return out


def _fields_attack(res: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for r in res.get("summary", []):
        d = f"{r['depth_db']:g}dB"
        out[f"rise_ms_{d}"] = r.get("rise_ms")
        out[f"tau_ms_{d}"] = r.get("tau_ms")
    return dict(list(out.items())[:8])


def _fields_distortion(res: dict[str, Any], bypass_used: bool) -> dict[str, Any]:
    out: dict[str, Any] = {"bypass_used": bypass_used}
    for c in res.get("carriers", []):
        steps = [s for s in c.get("steps", []) if _is_num(s.get("gr_db"))]
        if not steps:
            continue
        top = max(steps, key=lambda s: s["gr_db"])
        f = f"{c['freq_hz']:g}Hz"
        out[f"max_gr_db_{f}"] = top["gr_db"]
        out[f"thd_db_{f}_at_max_gr"] = top.get("thd_db")
    return dict(list(out.items())[:8])


def _analyze_rev8(kind: str, project: Path, probe: Path, recorded: Path, manifest: Path,
                  mode: Optional[str], adir: Path) -> dict[str, Any]:
    """Analysis of a hysteresis / detector / stereo link take; writes the analysis JSON to ``adir``.
    The result has ``valid`` (false: no signal or wrong wiring, ``reasons`` says why)."""
    if kind == "hysteresis":
        from .hysteresis_probe import analyze_hysteresis, save_hysteresis
        res = analyze_hysteresis(probe, recorded, manifest)
        save_hysteresis(res, adir)
    elif kind == "detector":
        from .detector_probe import analyze_detector, save_detector
        res = analyze_detector(probe, recorded, manifest)
        save_detector(res, adir)
    else:
        from .stereo_link_probe import analyze_stereo_link, save_stereo_link
        mp = _reference_model_for(project, mode)
        if mp is None:
            raise WizardError("no reference model in the project; analyse the reference take first "
                              "(the stereo link is classified against its model)")
        res = analyze_stereo_link(probe, recorded, _load_params(mp), manifest)
        save_stereo_link(res, adir)
    return res


def _fields_rev8(kind: str, res: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"valid": res.get("valid", True)}
    if kind == "hysteresis":
        for k in ("verdict", "width_short_db", "width_long_db", "width_ratio"):
            out[k] = res.get(k)
    elif kind == "detector":
        fo = res.get("first_order") or {}
        out.update(h0=fo.get("h0"), tau_ms=fo.get("tau_ms"), corner_hz=fo.get("corner_hz"),
                   rates=len([r for r in res.get("rates", []) if r.get("valid")]))
    else:
        for k in ("link", "ambiguous", "margin_db", "confidence", "correlation_effect_db"):
            out[k] = res.get(k)
    return out


def _find_pair_take(project: Path, take_dir: Path, tj: dict[str, Any],
                    want: str) -> Optional[Path]:
    """recorded.wav of the other distortion take (want = "in" or "out") of the same mode."""
    mode = _take_mode(take_dir, tj)
    for d in _take_dirs(project):
        if d == take_dir:
            continue
        o = _read_json(d / "take.json")
        if o.get("probe") != "distortion" or _take_settings(d, o).get("compressor") != want:
            continue
        if _take_mode(d, o) != mode or not (d / "recorded.wav").exists():
            continue
        return d / "recorded.wav"
    return None


def _find_bypass_take(project: Path, take_dir: Path, tj: dict[str, Any]) -> Optional[Path]:
    return _find_pair_take(project, take_dir, tj, "out")


BYPASS_SILENT_DB = -60.0     # mean fundamental gain below this: the carriers are silent
BYPASS_BELOW_IN_DB = 6.0     # bypass carriers this far below the compressor-in ones: wrong take


def _carrier_gains(probe: Path, rec: Path, manifest: dict[str, Any]
                   ) -> tuple[Optional[dict[str, Any]], dict[float, float]]:
    """(markers result, mean fundamental gain in dB per carrier) of a distortion recording."""
    from .distortion_probe import align, analyze_take
    al = align(probe, rec, manifest)
    out: dict[float, float] = {}
    for c in analyze_take(al, manifest):
        g = [s["gain_db"] for s in c["steps"] if _is_num(s.get("gain_db"))]
        out[float(c["freq_hz"])] = float(np.mean(g)) if g else -200.0
    return al.markers, out


def _bypass_problems(marked: bool, mk: Optional[dict[str, Any]], gains: dict[float, float],
                     gains_in: Optional[dict[float, float]]) -> tuple[list[str], list[str]]:
    """(problems, warnings). A level well below the compressor-in take is only a warning:
    makeup / auto-makeup can legitimately make compressor-in louder than bypass."""
    reasons: list[str] = []
    warns: list[str] = []
    if marked and not (mk and mk.get("found")):
        reasons.append("alignment markers not found in the compressor-out recording")
    for f, g in sorted(gains.items()):
        if g < BYPASS_SILENT_DB:
            reasons.append(f"the {f:g} Hz carrier is silent in the compressor-out recording")
        elif gains_in and f in gains_in and g < gains_in[f] - BYPASS_BELOW_IN_DB:
            warns.append(f"the {f:g} Hz carrier is {gains_in[f] - g:.1f} dB below the "
                         "compressor-in recording; is the COMPRESSOR switch really out? "
                         "(expected only with high make-up gain)")
    return reasons, warns


def _write_summary(adir: Path, summary: dict[str, Any]) -> None:
    _write_json(adir / "take_summary.json", summary)


def analyze_one(project: Path, take_dir: Path, validate: bool = True,
                validate_seconds: float = 60.0,
                log: Callable[[str], None] = print) -> tuple[int, dict[str, Any]]:
    """Analyse one take. Returns (exit code, take_summary). Exit code 0 ok, 2 take
    not usable (e.g. markers missing), 1 analysis error; the summary is written either way."""
    from .analysis import analyze_capture, model_from_analysis, save_analysis
    from .model import save_params
    from .report import write_report
    tj = _read_json(take_dir / "take.json")
    kind = tj.get("probe")
    if kind not in ("main", "main_long", "screen", "dynamics", "attack", "distortion") + REV8_PROBES:
        raise WizardError(f"{take_dir / 'take.json'}: unknown probe kind {kind!r}")
    adir = take_dir / "analysis"
    adir.mkdir(parents=True, exist_ok=True)
    mode = _take_mode(take_dir, tj)
    is_ref = _is_reference(project, tj)
    settings_file, settings = _settings_used(take_dir, tj, adir)
    summary: dict[str, Any] = {
        "version": 1, "analysis_version": ANALYSIS_VERSION, "take_id": tj.get("id"), "probe": kind,
        "mode": mode, "reference": is_ref, "ok": False, "reasons": [], "warnings": [], "fields": {},
        "markers": None, "analysis_dir": str(adir), "settings": settings}

    def fail(reason: str, error_kind: str) -> tuple[int, dict[str, Any]]:
        summary["reasons"].append(reason)
        summary["error"] = reason
        summary["error_kind"] = error_kind
        _write_summary(adir, summary)
        return 1, summary

    def resolve(v: Any) -> Path:
        return resolve_take_path(project, v)

    for key in ("probe_wav", "probe_manifest"):
        if not tj.get(key):
            return fail(f"take.json is missing {key!r}", "bad_take")
    probe, manifest = resolve(tj["probe_wav"]), resolve(tj["probe_manifest"])
    recorded = take_dir / "recorded.wav"
    for f in (probe, manifest, recorded):
        if not f.exists():
            return fail(f"file not found: {f}", "missing_file")
    rc = 0
    try:
        marked = bool(_read_json(manifest).get("markers"))
        mk = None
        if kind in ("main", "main_long"):
            declared = _project_topology(project)
            summary["topology_declared"] = declared
            res = analyze_capture(probe, recorded, manifest, validate=validate,
                                  settings_path=settings_file, validate_seconds=validate_seconds,
                                  topology=declared)
            save_analysis(res, adir / "analysis.json")
            save_params(model_from_analysis(res), adir / "model.json")
            write_report(res, adir / "report.html")
            summary["fields"] = _fields_main(res)
            mk = res.get("markers")
            summary["warnings"] = list(mk.get("warnings", [])) if mk else []
        elif kind == "screen":
            from .memory_screen import analyze_screen, save_screen, screen_fields
            res = analyze_screen(probe, recorded, manifest)
            summary["screen_result"] = res      # saved below, after the marker check
            summary["fields"] = screen_fields(res)
            mk = res.get("markers")
            summary["warnings"] = [str(w) for w in res.get("warnings", [])]
        elif kind == "dynamics":
            from .dynamics import analyze_dynamics, save_dynamics
            res = analyze_dynamics(probe, recorded, manifest)
            save_dynamics(res, adir, manifest)
            summary["fields"] = _fields_dynamics(res)
            mk = res.get("markers")
            summary["warnings"] = [str(w) for w in res.get("warnings", [])]
        elif kind == "attack":
            from .attack_probe import analyze_attack, save_attack
            mp = _reference_model_for(project, mode)
            model = _load_params(mp) if mp else None
            if model is None:
                summary["warnings"].append("no reference model in the project; the attack take "
                                           "was analysed without the model comparison")
            rel_s = settings.get("release_s")
            res = analyze_attack(probe, recorded, manifest, model,
                                 ref_release_ms=float(rel_s) * 1000.0 if _is_num(rel_s) else None)
            save_attack(res, adir)
            summary["fields"] = _fields_attack(res)
            mk = res.get("markers")
        elif kind in REV8_PROBES:
            res = _analyze_rev8(kind, project, probe, recorded, manifest, mode, adir)
            summary["fields"] = _fields_rev8(kind, res)
            mk = res.get("markers")
            summary["warnings"] = [str(w) for w in res.get("warnings", [])]
            if res.get("valid") is False:       # no signal / wrong wiring: the take is not usable
                summary["markers"] = _marker_info(mk)
                summary["ok"] = False
                summary["reasons"] += [str(r) for r in (res.get("reasons") or ["invalid take"])]
                _write_summary(adir, summary)
                return 2, summary
        else:  # distortion
            from .distortion_probe import analyze_distortion, save_distortion
            man_d = _read_json(manifest)
            if settings.get("compressor") == "out":
                mk_o, g_o = _carrier_gains(probe, recorded, man_d)
                in_rec = _find_pair_take(project, take_dir, tj, "in")
                g_in = _carrier_gains(probe, in_rec, man_d)[1] if in_rec else None
                problems, bwarns = _bypass_problems(marked, mk_o, g_o, g_in)
                summary["warnings"] += bwarns
                summary["fields"] = {"role": "bypass reference (analysed with the compressor-in take)",
                                     **{f"gain_db_{f:g}Hz": round(g, 2) for f, g in sorted(g_o.items())}}
                summary["markers"] = _marker_info(mk_o)
                summary["bypass_used"] = False
                summary["ok"] = not problems
                summary["reasons"] += problems
                _write_summary(adir, summary)
                return (2 if problems else 0), summary
            bypass = _find_bypass_take(project, take_dir, tj)
            if bypass is not None:
                mk_b, g_b = _carrier_gains(probe, bypass, man_d)
                problems, bwarns = _bypass_problems(marked, mk_b, g_b,
                                                    _carrier_gains(probe, recorded, man_d)[1])
                summary["warnings"] += bwarns
                if problems:
                    summary["warnings"].append("compressor-out take ignored (" + "; ".join(problems)
                                               + "); single-take distortion analysis only")
                    bypass = None
            mp = _reference_model_for(project, mode)
            res = analyze_distortion(probe, recorded, manifest, bypass,
                                     _load_params(mp) if mp else None)
            save_distortion(res, adir)
            summary["fields"] = _fields_distortion(res, bypass is not None)
            summary["bypass_used"] = bypass is not None
            if bypass is None and not summary["warnings"]:
                summary["warnings"].append("no compressor-out take recorded yet; single-take "
                                           "distortion analysis only")
            mk = res.get("markers")
        summary["markers"] = _marker_info(mk)
        summary["ok"] = True
        if marked and not (mk and mk.get("found")):
            summary["ok"] = False
            summary["reasons"].append("alignment markers not found in the recording; "
                                      "retake or check the levels")
            rc = 2
        sres = summary.pop("screen_result", None)
        if sres is not None:        # a failed take leaves a memory_screen.json marked not ok
            from .memory_screen import save_screen
            sres["ok"] = bool(summary["ok"])
            save_screen(sres, adir)
        if summary["ok"] and is_ref and kind in ("main", "main_long"):
            _publish_reference_model(project, take_dir, adir, mode)
    except Exception as exc:  # noqa: BLE001 - recorded in the summary, exit 1
        summary.pop("screen_result", None)
        summary["ok"] = False
        summary["error"] = f"{type(exc).__name__}: {exc}"
        summary["reasons"].append(summary["error"])
        rc = 1
    _write_summary(adir, summary)
    return rc, summary


def _publish_reference_model(project: Path, take_dir: Path, adir: Path, mode: Optional[str]) -> None:
    """reference_model_<slug>.json for the take's mode, and reference_model.json when this
    is the first mode in plan order (no modes: the first reference take)."""
    src = adir / "model.json"
    if mode:
        shutil.copy2(src, project / f"reference_model_{_slug(mode)}.json")
    modes = _plan_modes(project)
    if modes:
        first = mode == modes[0]
    else:
        refs = _reference_takes(project)
        first = not refs or refs[0][0].resolve() == take_dir.resolve()
    if first:
        shutil.copy2(src, project / "reference_model.json")


def _resolve_take(project: Path, take: str) -> Path:
    p = Path(take)
    if p.is_dir():
        return p
    q = project / "takes" / take
    if q.is_dir():
        return q
    raise WizardError(f"take folder not found: {take}")


def _print_summary(s: dict[str, Any]) -> None:
    print(f"take {s.get('take_id')} ({s['probe']}): {'ok' if s['ok'] else 'NOT OK'}")
    for k, v in s["fields"].items():
        print(f"  {k:<26}: {v}")
    for r in s["reasons"]:
        print(f"  problem: {r}")
    for w in s["warnings"]:
        print(f"  warning: {w}")


def cmd_analyze_take(args: argparse.Namespace) -> int:
    def body(a: argparse.Namespace) -> tuple[int, dict[str, Any]]:
        project = Path(a.project).resolve()
        if not project.is_dir():
            raise WizardError(f"project folder not found: {project}")
        take_dir = _resolve_take(project, a.take).resolve()
        rc, s = analyze_one(project, take_dir, validate=not a.no_validate,
                            validate_seconds=a.validate_seconds)
        _print_summary(s)
        return rc, {"take": s.get("take_id"), "probe": s["probe"], "summary": str(
            Path(s["analysis_dir"]) / "take_summary.json"), "fields": s["fields"],
            "reasons": s["reasons"], "take_ok": s["ok"]}
    return _execute(args, "analyze-take", body)


def _needs_analysis(project: Path, d: Path, tj: dict[str, Any]) -> bool:
    sj = d / "analysis" / "take_summary.json"
    if not sj.exists():
        return True
    rec = d / "recorded.wav"
    if rec.stat().st_mtime > sj.stat().st_mtime:
        return True
    try:
        s = json.loads(sj.read_text(encoding="utf-8"))
    except ValueError:
        return True
    if s.get("error_kind") == "missing_file":
        return True
    if tj.get("probe") in ("main", "main_long", "dynamics") and s.get("analysis_version") != ANALYSIS_VERSION:
        return True     # no stamp or another version: analysed by older code (Revision 10)
    if tj.get("probe") in ("main", "main_long") and s.get("ok") and (
            s.get("topology_declared", "auto") != _project_topology(project)):
        return True     # the declared topology changed: the take model follows it
    if tj.get("probe") == "screen":            # re-analyse screens made by an older metric
        from .memory_screen import VERSION as _SCREEN_VERSION
        try:
            ms = json.loads((d / "analysis" / "memory_screen.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return True
        if ms.get("version") != _SCREEN_VERSION:
            return True
    if tj.get("probe") == "distortion" and _take_settings(d, tj).get("compressor") != "out":
        by = _find_bypass_take(project, d, tj)
        if by is not None:
            if by.stat().st_mtime > sj.stat().st_mtime:      # the bypass was (re)recorded
                return True
            if s.get("bypass_used") is False:
                return not any("ignored" in w for w in s.get("warnings", []))
    return False


# ---------------------------------------------------------------------------
# release behaviours: memory fits, the gate and the superset model (Revision 7, phase 3)
# ---------------------------------------------------------------------------

FIT_BUDGET_DEFAULT_S = 60.0                  # wall seconds per variant fit (env COMPLENS_FIT_BUDGET)
FIT_BUDGET_ENV = "COMPLENS_FIT_BUDGET"
SUM_FIT_VARIANTS = ["opto K=2 +dose", "opto K=3 +dose"]        # dyn_opto, sum form
JOINT_FIT_VARIANT = "opto K=3 +dose +lvl +hist"                # dyn_opto, joint with the main probe
MAX_FIT_VARIANTS = ["opto K=2 max", "opto K=2 max +dose"]      # dyn_auto, max form
FIXED_FIT_VARIANTS = ["opto K=2 +dose"]                        # dyn_r<x>, programme-dependent fixed
# Gate: the best memory variant (lowest BIC, fewest parameters within 10 BIC) against the best plain
# (single / combined) fit of the same trace under the same objective. Bound flags never block.
GATE_MIN_OBJECTIVE_GAIN = 0.15               # objective must improve by at least 15 %
GATE_HOLDOUT_TOLERANCE = 0.10                # held-out RMSE may be at most 10 % worse
# Inferred behaviours: templates scaled so their fastest release branch matches the fixed release.
# opto: LA-2A hardware session 2, K=3 +dose structure (validation_runs/hardware/la2a_15min_s2/
# model_la2a_opto.json: weights, branch 1 and 2 charge times, release times, dose); the level and
# history attack terms of that fit are dropped (they were tuned to its 88 ms attack). auto: the SSL
# mono max-form K=2 model (validation_runs/hardware/ssl_mono/model_ssl_opto.json). The unit's own
# attack is kept (no attack override). Only the fastest release branch is set to the fixed release; the
# slower branches keep the template's absolute times, raised to at least 3x the fast branch and capped at
# the fitter's upper bound; the charge times are unchanged.
OPTO_TEMPLATE = {
    "name": "LA-2A K=3 +dose (la2a_15min_s2)", "release_mode": "opto", "opto_combine": "sum",
    "opto_weights": [0.8318288300432727, 0.12360003270529071, 0.0445711372514366],
    "opto_charge_ms": [None, 111.74968157948364, 4708.527596550001],
    "opto_release_ms": [13.658003974004133, 1559.5992697112026, 7762.3001688925215],
    "opto_dose_k": 15.58627405660779, "max_charge_ms": 60000.0, "max_release_ms": 30000.0}
AUTO_TEMPLATE = {
    "name": "SSL mono K=2 max (ssl_mono)", "release_mode": "opto", "opto_combine": "max",
    "opto_weights": [1.0, 0.945371316585245],
    "opto_charge_ms": [None, 636.9976020970491],
    "opto_release_ms": [59.6887888286011, 3375.2988049689156],
    "opto_dose_k": 0.0, "max_charge_ms": 30000.0, "max_release_ms": 30000.0}
BEHAVIOUR_ORDER = ("fixed", "auto", "opto")
_OPTO_BLOCK_FIELDS = ("release_mode", "attack_ms", "hold_ms", "opto_weights", "opto_charge_ms",
                      "opto_release_ms", "opto_dose_k", "opto_level_k", "opto_hist_k",
                      "opto_hist_mid", "opto_creep", "opto_combine", "opto_lin_db_s")


def _take_behaviour(settings: dict[str, Any], tid: Any) -> str:
    b = settings.get("release_behaviour")
    if b in BEHAVIOUR_ORDER:
        return str(b)
    t = str(tid or "")
    for name in ("opto", "auto"):
        if t == f"dyn_{name}" or t.startswith(f"dyn_{name}_"):
            return name
    return "fixed"


def fixed_release_ms(block: dict[str, Any]) -> float:
    """The release time (ms) a behaviour block stands for: the exponential for single / program, the
    fast time for dual / auto, the fastest branch for opto."""
    mode = block.get("release_mode", "single")
    if mode == "opto" and block.get("opto_release_ms"):
        return float(min(block["opto_release_ms"]))
    if mode in ("dual", "auto") and float(block.get("release_fast_ms") or 0.0) > 0.0:
        return float(block["release_fast_ms"])
    return float(block.get("release_ms") or 100.0)


def _ref_block(model: Any) -> dict[str, Any]:
    """The release fields of a (single-behaviour) model as a block, without an attack override."""
    from .model import RELEASE_BLOCK_FIELDS
    out: dict[str, Any] = {}
    for f in RELEASE_BLOCK_FIELDS:
        if f == "attack_ms":
            continue
        v = getattr(model, f)
        out[f] = [list(x) if isinstance(x, (list, tuple)) else x for x in v] if isinstance(v, list) else v
    return out


def _opto_block(model: Any) -> dict[str, Any]:
    """The opto release fields of a fitted model (with its fitted attack)."""
    out: dict[str, Any] = {}
    for f in _OPTO_BLOCK_FIELDS:
        v = getattr(model, f)
        out[f] = list(v) if isinstance(v, list) else v
    return out


def _plain_block(params: dict[str, float]) -> dict[str, Any]:
    """A single-exponential block (plus the linear term of the combined law) from a plain fit."""
    return {"release_mode": "single", "release_ms": float(params["release_ms"]),
            "release_lin_db_s": float(params.get("release_lin_db_s", 0.0)),
            "attack_ms": float(params["attack_ms"])}


SLOW_BRANCH_FLOOR = 3.0      # slower branches are at least this many times the scaled fastest branch


def scaled_template(kind: str, attack_ms: float, fixed_ms: float) -> tuple[dict[str, Any], dict[str, Any]]:
    """(block, info) of the opto (``kind`` "opto") or auto (``"auto"``) template for a fixed release of
    ``fixed_ms``: the fastest release branch is set to ``fixed_ms``; the slower branches keep the
    template's absolute time constants, raised to at least SLOW_BRANCH_FLOOR x ``fixed_ms`` where needed
    and capped at the fit bounds; the charge constants are unchanged except branch 0, which charges with
    the unit's ``attack_ms``."""
    t = OPTO_TEMPLATE if kind == "opto" else AUTO_TEMPLATE
    fast = int(np.argmin(t["opto_release_ms"]))
    floor = SLOW_BRANCH_FLOOR * float(fixed_ms)
    rel, raised, capped = [], False, False
    for i, x in enumerate(t["opto_release_ms"]):
        if i == fast:
            rel.append(float(fixed_ms))
            continue
        v = max(float(x), floor)
        raised = raised or v > x
        if v > t["max_release_ms"]:
            v, capped = t["max_release_ms"], True
        rel.append(float(v))
    chg = [float(attack_ms)] + [float(x) for x in t["opto_charge_ms"][1:]]
    block = {"release_mode": "opto", "opto_combine": t["opto_combine"],
             "opto_weights": list(t["opto_weights"]), "opto_charge_ms": chg, "opto_release_ms": rel,
             "opto_dose_k": float(t["opto_dose_k"]), "opto_level_k": 0.0, "opto_hist_k": 0.0,
             "opto_hist_mid": False, "opto_creep": 0.0, "opto_lin_db_s": 0.0, "hold_ms": 0.0}
    return block, {"template": t["name"], "fixed_release_ms": float(fixed_ms),
                   "template_fast_ms": float(t["opto_release_ms"][fast]),
                   "slow_branches_raised_to_3x_fast": bool(raised), "capped_to_fit_bounds": bool(capped)}


def _t(d: dict[str, Any], *keys: str) -> Any:
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def gate_memory_fit(rep: dict[str, Any]) -> dict[str, Any]:
    """The gate of Revision 7 on a ``fit_project_behaviour`` result (see the GATE_* constants).

    The candidate is ``rep["recommended"]``, the comparison the plain fit (single / combined) with
    the lowest objective. Passed = objective gain >= GATE_MIN_OBJECTIVE_GAIN and the mean |ln t90|
    error is lower and the held-out RMSE is at most GATE_HOLDOUT_TOLERANCE above the plain one.
    Bound flags are listed, never blocking."""
    variants, plain = rep.get("variants") or {}, rep.get("plain") or {}
    out: dict[str, Any] = {"passed": False, "variant": rep.get("recommended"), "plain": None,
                           "reasons": [], "checks": {}, "flags": []}
    if not variants or rep.get("recommended") not in variants:
        out["reasons"].append("no memory fit")
        return out
    best = variants[rep["recommended"]]
    out["flags"] = list(best.get("flags") or [])
    out["objective"] = float(best["objective_value"])
    out["t90_mean_abs_ln"] = _t(best, "t90_error", "mean_abs_ln")
    out["holdout_rmse_db"] = best.get("holdout_rmse_db")
    out["joint"] = bool(best.get("joint", False))
    if not plain:
        out["reasons"].append("no plain comparison fit")
        return out
    pn = min(plain, key=lambda n: plain[n]["objective_value"])
    pl = plain[pn]
    out["plain"] = pn
    out["plain_objective"] = float(pl["objective_value"])
    out["plain_t90_mean_abs_ln"] = _t(pl, "t90_error", "mean_abs_ln")
    out["plain_holdout_rmse_db"] = pl.get("holdout_rmse_db")
    gain = 1.0 - out["objective"] / max(out["plain_objective"], 1e-12)
    out["gain"] = gain
    t_b, t_p = out["t90_mean_abs_ln"], out["plain_t90_mean_abs_ln"]
    h_b, h_p = out["holdout_rmse_db"], out["plain_holdout_rmse_db"]
    ok_obj = gain >= GATE_MIN_OBJECTIVE_GAIN
    ok_t90 = t_b is not None and (t_p is None or t_b < t_p)
    ok_hold = h_b is None or h_p is None or h_b <= h_p * (1.0 + GATE_HOLDOUT_TOLERANCE)
    out["checks"] = {"objective": bool(ok_obj), "t90": bool(ok_t90), "holdout": bool(ok_hold)}
    if not ok_obj:
        out["reasons"].append(f"objective gain {gain * 100:.1f} % < {GATE_MIN_OBJECTIVE_GAIN * 100:.0f} %")
    if not ok_t90:
        out["reasons"].append("t90 error does not improve"
                              + ("" if t_b is not None else " (no measured t90 cells)"))
    if not ok_hold:
        out["reasons"].append(f"held-out RMSE {h_b:.3f} dB is more than "
                              f"{GATE_HOLDOUT_TOLERANCE * 100:.0f} % above the plain {h_p:.3f} dB")
    out["passed"] = bool(ok_obj and ok_t90 and ok_hold)
    return out


def _slim_settings(settings: Optional[dict[str, Any]]) -> dict[str, Any]:
    """The knob settings of a take without the plugin parameter dump (it can be 100 kB)."""
    return {k: v for k, v in (settings or {}).items()
            if k in ("release_behaviour", "release_s", "attack_ms", "ratio", "mode", "compressor")}


def fit_record(rep: dict[str, Any], take_id: str, behaviour: str, mode: Optional[str] = None,
               settings: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Everything the superset assembly needs from one take's fit: the gate, the memory block (the
    recommended variant), the plain block (the best plain fit), the metrics and the t90 table."""
    gate = gate_memory_fit(rep)
    rec: dict[str, Any] = {"take": take_id, "behaviour": behaviour, "mode": mode, "error": None,
                           "form": rep.get("form"), "gate": gate, "device": rep.get("device"),
                           "seconds": rep.get("seconds_total"), "cached": list(rep.get("cached") or []),
                           "all_cached": bool(rep.get("cached")) and len(rep["cached"]) ==
                           len(rep.get("variants") or {}) + len(rep.get("plain") or {}),
                           "fit_seconds_orig": round(sum(float(v.get("seconds") or 0.0) for v in
                                                         list((rep.get("variants") or {}).values())
                                                         + list((rep.get("plain") or {}).values())), 1),
                           "settings": _slim_settings(settings),
                           "memory_block": None, "plain_block": None, "t90_vs_burst": [],
                           "joint_error": rep.get("joint_error"),
                           "candidates": {n: {"objective": v["objective_value"], "bic": v.get("bic"),
                                              "n_params": v.get("n_params"), "joint": bool(v.get("joint")),
                                              "t90_mean_abs_ln": _t(v, "t90_error", "mean_abs_ln"),
                                              "holdout_rmse_db": v.get("holdout_rmse_db"),
                                              "seconds": v.get("seconds"), "flags": list(v.get("flags") or [])}
                                          for n, v in (rep.get("variants") or {}).items()}}
    if rep.get("model") is not None:
        rec["memory_block"] = _opto_block(rep["model"])
    if gate.get("plain"):
        pp = rep["plain"][gate["plain"]]
        rec["plain_block"] = _plain_block(pp["params"])
        rec["plain_name"] = gate["plain"]
    plain_rows: dict[Any, Any] = {}
    if gate.get("plain") and rep.get("t90_vs_burst_plain"):
        plain_rows = {r["cell"]: r for r in rep["t90_vs_burst_plain"].get(gate["plain"], [])}
    for r in rep.get("t90_vs_burst") or []:
        rec["t90_vs_burst"].append(dict(r, t90_plain_ms=_t(plain_rows, r["cell"], "t90_pred_ms")))
    return rec


def _form_label(block: dict[str, Any]) -> str:
    mode = block.get("release_mode", "single")
    if mode == "opto":
        k = len(block.get("opto_weights") or [])
        extra = "".join(f" +{n}" for n, f in (("dose", "opto_dose_k"), ("lvl", "opto_level_k"),
                                              ("hist", "opto_hist_k"), ("creep", "opto_creep"),
                                              ("lin", "opto_lin_db_s")) if float(block.get(f) or 0.0) > 0.0)
        return f"opto {block.get('opto_combine', 'sum')} K={k}{extra}"
    if float(block.get("release_lin_db_s") or 0.0) > 0.0 and mode == "single":
        return "single + linear (combined law)"
    return mode


def _fit_meta(rec: dict[str, Any], used: str) -> dict[str, Any]:
    g = rec["gate"]
    keys = ("variant", "plain", "objective", "plain_objective", "gain", "t90_mean_abs_ln",
            "plain_t90_mean_abs_ln", "holdout_rmse_db", "plain_holdout_rmse_db")
    meta: dict[str, Any] = {k: g[k] for k in keys if g.get(k) is not None}
    meta.update({"take": rec["take"], "used": used, "gate": "passed" if g.get("passed") else "failed",
                 "device": rec.get("device"), "seconds": round(float(rec.get("seconds") or 0.0), 1),
                 "flags": list(g.get("flags") or [])})
    if g.get("reasons"):
        meta["gate_reasons"] = list(g["reasons"])
    return meta


def assemble_release_behaviours(ref_model: Any, ref_id: Optional[str], ref_behaviour: str,
                                fits: list[dict[str, Any]],
                                fixed_take: Optional[tuple[str, Any]] = None,
                                skipped: Optional[dict[str, str]] = None
                                ) -> tuple[dict[str, dict[str, Any]], str, list[dict[str, Any]]]:
    """``(release_behaviours, release_default, table rows)`` of the superset model.

    ``fits``: :func:`fit_record` results of the analysed dynamics takes of this model's mode (a take
    whose fit failed carries ``error``). ``fixed_take`` = ``(take id, model)`` of a non-reference
    fixed-release main take (used for the fixed block when the reference is not fixed).

    * fixed: the reference model's release when the reference behaviour is fixed (the gated fit of a
      dyn_r<x> take replaces it); else the fixed-release main take; else inferred from the plain fit of
      a dynamics take (or, with none, the reference model's release).
    * auto / opto: the gated fit of their dynamics take (memory block when the gate passes, else the
      plain release: the reference model's when the reference is that behaviour, else the plain fit
      of that take); the reference model's release for a reference of that behaviour without a take;
      otherwise the template scaled to the fixed release (``measured`` False).
    * the default is the reference behaviour."""
    if ref_behaviour not in BEHAVIOUR_ORDER:
        ref_behaviour = "fixed"
    ref_blk = _ref_block(ref_model)
    good = [f for f in fits if not f.get("error")]
    by: dict[str, Optional[dict[str, Any]]] = {}
    for b in BEHAVIOUR_ORDER:
        c = [f for f in good if f["behaviour"] == b]
        if b == "fixed" and ref_behaviour == "fixed" and len(c) > 1:       # the take at the reference release
            rs = (ref_model.release_ms / 1000.0)
            c.sort(key=lambda f: abs(float(f.get("settings", {}).get("release_s") or 1e9) - rs))
        by[b] = c[0] if c else None
    skipped = skipped or {}

    def skipped_note(b: str) -> str:
        return skipped.get(b, "")
    failed: dict[str, dict[str, Any]] = {}
    for f in fits:
        if f.get("error") and f["behaviour"] not in failed:
            failed[f["behaviour"]] = f

    def fail_note(b: str, tail: str) -> str:
        f = failed[b]
        return f"fit of {f['take']} failed: {f['error']} - {tail}"
    blocks: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []

    def put(name: str, block: dict[str, Any], measured: bool, source: str, rec: Optional[dict[str, Any]],
            used: Optional[str], note: str = "", info: Optional[dict[str, Any]] = None,
            inferred_from_plain: bool = False) -> None:
        # inferred_from_plain: the block is the plain fit of a take recorded at another behaviour; that
        # take's gate says nothing about this behaviour.
        meta = _fit_meta(rec, used or "") if rec is not None else {}
        if inferred_from_plain:
            meta = {"take": rec["take"], "plain": rec["gate"].get("plain"), "used": "plain",
                    "plain_objective": rec["gate"].get("plain_objective"), "gate": "n/a"}
        if info:
            meta.update(info)
        if note:
            meta["note"] = note
        b = dict(block)
        if not measured:
            b.pop("attack_ms", None)            # inferred blocks use the model's attack
        b.update({"measured": bool(measured), "source": source, "fit": meta})
        blocks[name] = b
        g = rec["gate"] if rec is not None else {}
        rows.append({
            "behaviour": name, "measured": bool(measured), "source": source, "form": _form_label(block),
            "variant": g.get("variant") if used == "memory" else (g.get("plain") if used == "plain" else None),
            "objective": g.get("objective") if used == "memory" else g.get("plain_objective") if rec else None,
            "plain_objective": g.get("plain_objective"),
            "gain": g.get("gain") if rec and not inferred_from_plain else None,
            "gate": "n/a" if inferred_from_plain else
            (("passed" if g.get("passed") else "failed") if rec is not None else "not run"),
            "gate_reasons": [] if inferred_from_plain else list(g.get("reasons") or []),
            "flags": [] if inferred_from_plain else list(g.get("flags") or []),
            "device": rec.get("device") if rec and measured else None,
            "seconds": rec.get("seconds") if rec and measured else None,
            "cached": bool(rec and measured and rec.get("all_cached")),
            "orig_seconds": rec.get("fit_seconds_orig") if rec and measured else None,
            "take": rec["take"] if rec else None, "note": note, "default": False})

    # fixed
    rec = by["fixed"]
    if ref_behaviour == "fixed":
        if rec is not None and rec["gate"]["passed"] and rec["memory_block"]:
            put("fixed", rec["memory_block"], True, rec["take"], rec, "memory",
                "programme-dependent fixed release modelled (gate passed)")
        else:
            put("fixed", ref_blk, True, str(ref_id), rec, None,
                "memory fit failed the gate: plain release used" if rec is not None
                else fail_note("fixed", "plain release used") if "fixed" in failed
                else skipped_note("fixed") if skipped_note("fixed") else "")
    elif fixed_take is not None:
        fblk = _ref_block(fixed_take[1])
        if abs(float(fixed_take[1].attack_ms) - float(ref_model.attack_ms)) > 1e-9:
            fblk["attack_ms"] = float(fixed_take[1].attack_ms)       # that take's own attack
        put("fixed", fblk, True, fixed_take[0], None, None,
            f"release of the fixed-release take {fixed_take[0]}")
    else:
        src = next((f for f in ([by[ref_behaviour]] + [by[b] for b in BEHAVIOUR_ORDER]) if f and f.get("plain_block")),
                   None)
        if src is not None:
            put("fixed", src["plain_block"], False, f"inferred: plain fit of {src['take']}", src, "plain",
                "not measured: the unit has no recorded fixed release", inferred_from_plain=True)
        else:
            fb = next((b for b in (ref_behaviour,) + tuple(BEHAVIOUR_ORDER) if b in failed), None)
            put("fixed", ref_blk, False, f"inferred: reference model of {ref_id}", None, None,
                fail_note(fb, "not measured: reference release used") if fb is not None
                else "not measured: no fixed-release take and no dynamics take")
    fixed_ms = fixed_release_ms(blocks["fixed"])
    attack = float(ref_model.attack_ms)
    # auto / opto
    for b in ("auto", "opto"):
        rec = by[b]
        if rec is not None:
            if rec["gate"]["passed"] and rec["memory_block"]:
                put(b, rec["memory_block"], True, rec["take"], rec, "memory",
                    f"modelled: {rec['gate'].get('variant')}")
            elif ref_behaviour == b:
                put(b, ref_blk, True, str(ref_id), rec, None,
                    "memory fit failed the gate: plain release (reference model) used")
            else:
                pb = rec.get("plain_block")
                if pb:
                    put(b, pb, True, rec["take"], rec, "plain",
                        "memory fit failed the gate: plain release used")
                else:
                    blk, info = scaled_template(b, attack, fixed_ms)
                    put(b, blk, False, f"inferred: {info['template']}", rec, None,
                        "not measured: the fit gave no plain release", info)
        elif ref_behaviour == b:
            put(b, ref_blk, True, str(ref_id), None, None,
                fail_note(b, "plain release used") if b in failed else "reference take only (no dynamics take)")
        else:
            blk, info = scaled_template(b, attack, fixed_ms)
            put(b, blk, False, f"inferred: {info['template']}", None, None,
                fail_note(b, "not measured: inferred template used") if b in failed
                else "not measured: no dynamics take for this behaviour", info)
    for r in rows:
        r["default"] = r["behaviour"] == ref_behaviour
    ordered = {b: blocks[b] for b in BEHAVIOUR_ORDER}
    return ordered, ref_behaviour, [next(r for r in rows if r["behaviour"] == b) for b in BEHAVIOUR_ORDER]


def _fixed_take_model(project: Path, rows: list[dict[str, Any]], mode: Optional[str],
                      ref_id: Any) -> Optional[tuple[str, Any]]:
    """(id, model) of the first non-reference fixed-release main take of ``mode`` with a model."""
    from .model import CompressorParams
    for r in rows:
        if (r.get("probe") not in ("main", "main_long") or r.get("reference") or not r.get("ok")
                or r.get("id") == ref_id or (r.get("mode") or None) != (mode or None)
                or _take_behaviour(r.get("settings") or {}, r.get("id")) != "fixed"
                or not r.get("analysis")):
            continue
        mp = project / r["analysis"] / "model.json"
        if mp.exists():
            try:
                return str(r["id"]), CompressorParams.from_dict(json.loads(mp.read_text(encoding="utf-8")))
            except (ValueError, TypeError):
                continue
    return None


def default_fit_budget(value: Optional[float] = None) -> float:
    """Seconds per variant: ``value``, else COMPLENS_FIT_BUDGET, else FIT_BUDGET_DEFAULT_S."""
    if value is not None:
        return float(value)
    env = os.environ.get(FIT_BUDGET_ENV)
    try:
        return float(env) if env else FIT_BUDGET_DEFAULT_S
    except ValueError:
        return FIT_BUDGET_DEFAULT_S


_print_lock = threading.Lock()


def locked_print(msg: str = "") -> None:
    """print() through the lock shared with the progress lines (the ticker thread prints too)."""
    with _print_lock:
        print(msg, flush=True)


def print_progress(stage: str, fraction: float, text: str) -> None:
    """The machine-readable progress line the wizard app shows: ``PROGRESS <stage> <0-1> <text>``."""
    with _print_lock:
        print(f"PROGRESS {stage} {max(0.0, min(1.0, fraction)):.3f} {text}", flush=True)


class _FitTicker:
    """Emits a progress line when a fit starts and every ``period`` seconds while it runs."""

    def __init__(self, emit: Callable[[str, float, str], None], total_s: float, device: str,
                 lo: float = 0.3, hi: float = 0.9, period: float = 3.0):
        self.emit, self.total, self.dev, self.lo, self.hi = emit, max(total_s, 1.0), device, lo, hi
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.take = self.label = ""
        self.t0: Optional[float] = None
        self.budget = 0.0
        self.done = 0.0
        self.period = period
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def step(self, take: str, label: str, budget: float) -> None:
        with self._lock:
            if self.t0 is not None:
                self.done += self.budget
            self.take, self.label, self.t0, self.budget = take, label, time.time(), float(budget)
        self._emit()

    def _emit(self) -> None:
        with self._lock:
            if self.t0 is None:
                return
            el = min(time.time() - self.t0, self.budget)
            frac = self.lo + (self.hi - self.lo) * min(1.0, (self.done + el) / self.total)
            text = f"{self.take} {self.label} {el:.0f}/{self.budget:.0f} s on {self.dev}"
        self.emit("fit", frac, text)

    def _run(self) -> None:
        while not self._stop.wait(self.period):
            self._emit()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)


def _fit_plan(row: dict[str, Any]) -> tuple[str, str, list[str], Optional[str]]:
    """(behaviour, form, variants, joint variant) fitted for a dynamics take."""
    beh = _take_behaviour(row.get("settings") or {}, row.get("id"))
    if beh == "opto":
        return beh, "sum", SUM_FIT_VARIANTS, JOINT_FIT_VARIANT
    if beh == "auto":
        return beh, "max", MAX_FIT_VARIANTS, None
    return beh, "sum", FIXED_FIT_VARIANTS, None


def _fit_log(log: Callable[[str], None], msg: str) -> None:
    """Fit log lines without the per-generation search chatter."""
    if re.match(r"\s*(gen \d+|start ->|init)", msg):
        return
    log("  " + msg)


def _load_opto_torch():
    from . import opto_torch
    return opto_torch


def _fail_records(dyn: list[dict[str, Any]], msg: str) -> list[dict[str, Any]]:
    return [{"take": str(r["id"]), "behaviour": _fit_plan(r)[0], "mode": r.get("mode"), "error": msg,
             "settings": _slim_settings(r.get("settings"))} for r in dyn]


def fit_release_memory(project: Path, rows: list[dict[str, Any]], budget_s: float, device: str = "auto",
                       log: Callable[[str], None] = locked_print,
                       progress: Callable[[str, float, str], None] = print_progress,
                       refit: bool = False, skip: Optional[dict[str, str]] = None,
                       topology: Optional[str] = None, fit_sub: str = "", closed_loop: bool = False,
                       band: tuple[float, float] = (0.3, 0.75)) -> dict[str, Any]:
    """Fit every analysed dynamics take, one after the other (the CUDA-graph cache of opto_torch is
    not thread safe), save ``deliverables/fits/<take>/`` and return ``{"records": [fit_record ...],
    "device", "seconds", "available", "skipped"}``. ``skip`` maps take ids not to fit to the reason.
    Never raises: a missing torch or a bad device gives every take an error record (``available``
    False), a failing fit gives that take one; the release then falls back to the plain / inferred one.

    Revision 10: ``topology`` ("feedforward" | "feedback"; None keeps the reference take's) selects the
    static fit the dynamics are fitted against; ``fit_sub`` is appended to the take folder under
    ``deliverables/fits``; with ``closed_loop`` every record also gets ``closed_loop``: the GR RMSE of the
    free-running audio-rate model of the fit against the measured GR (``opto_fit.closed_loop_validation``,
    cached), the input of the topology decision. ``band``: PROGRESS range of this call."""
    out: dict[str, Any] = {"records": [], "device": None, "device_name": None, "seconds": 0.0,
                           "available": True, "budget_s": budget_s, "skipped": []}
    dyn_all = [r for r in rows if r.get("probe") == "dynamics" and r.get("ok")]
    dyn = []
    for r in dyn_all:
        why = (skip or {}).get(str(r["id"]))
        if why:
            log(f"not fitting {r['id']}: {why}")
            out["skipped"].append({"take": str(r["id"]), "behaviour": _fit_plan(r)[0], "reason": why})
        else:
            dyn.append(r)
    if not dyn:
        return out
    t0 = time.time()
    try:
        opto_torch = _load_opto_torch()
        dev = opto_torch.resolve_device("auto" if device in (None, "") else device)
        name = ""
        if dev.type == "cuda":
            import torch
            name = torch.cuda.get_device_name(dev)
    except Exception as exc:  # noqa: BLE001 - torch missing / broken (ImportError, OSError), bad device
        why = (f"memory fitting needs torch ({exc})" if isinstance(exc, ImportError)
               else f"memory fitting unavailable ({type(exc).__name__}: {exc})")
        log(f"{why}; skipping the fits (same as --no-fit)")
        out["available"] = False
        out["error"] = why
        out["records"] = _fail_records(dyn, why)
        return out
    out["device"] = dev.type
    out["device_name"] = name
    log(f"memory fitting on {dev.type}{' (' + name + ')' if name else ''}, {budget_s:g} s per variant, "
        f"{len(dyn)} dynamics take(s)")
    total = 0.0
    tick = 1.0 + (opto_torch.of.REFINE_TICK_FRACTION if topology == "feedback" else 0.0)   # refinement adds time
    for r in dyn:
        _, form, variants, joint = _fit_plan(r)
        total += ((len(variants) + (2.5 if joint else 0)) * budget_s + 2 * min(budget_s, 20.0)) * tick
    ticker = _FitTicker(progress, total, dev.type, lo=band[0], hi=band[1])
    try:
        for r in dyn:
            tid = str(r["id"])
            beh, form, variants, joint = _fit_plan(r)
            fdir = project / "deliverables" / "fits" / (tid + fit_sub)
            log(f"fitting {tid} ({beh}, {form} form{', ' + topology if topology else ''}) ...")
            try:
                rep = opto_torch.fit_project_behaviour(
                    project, tid, form=form, variants=variants, device=dev, budget_s=budget_s, joint=joint,
                    out_dir=fdir, model_name=tid, log=lambda m: _fit_log(log, m), refit=refit,
                    on_step=lambda label, secs, tid=tid: ticker.step(
                        tid, label[5:] if label.startswith("opto ") else label, secs),
                    topology=topology)
                rec = fit_record(rep, tid, beh, r.get("mode"), r.get("settings"))
                rec["topology"] = (rep.get("info") or {}).get("topology")
                if closed_loop:
                    rec["closed_loop"] = _closed_loop_record(project, tid, rep, topology, opto_torch, refit, log)
                rec["files"] = sorted(_rel(p, project) for p in fdir.glob("*") if p.is_file())
            except Exception as exc:  # noqa: BLE001 - a failed fit falls back to the plain / inferred release
                msg = f"{type(exc).__name__}: {exc}"
                log(f"fit of {tid} failed: {msg}")
                out["records"].append(_fail_records([r], msg)[0])
                continue
            g = rec["gate"]
            log(f"gate {tid}: {'PASSED' if g['passed'] else 'failed'} - {g.get('variant')} objective "
                f"{g.get('objective', float('nan')):.4f} vs plain {g.get('plain_objective', float('nan')):.4f}"
                f" ({(g.get('gain') or 0) * 100:.1f} % better)"
                + ("" if g["passed"] else "; " + "; ".join(g["reasons"])))
            out["records"].append(rec)
    finally:
        ticker.stop()
    out["seconds"] = round(time.time() - t0, 1)
    return out


def _closed_loop_record(project: Path, tid: str, rep: dict[str, Any], topology: Optional[str],
                        opto_torch: Any, refit: bool, log: Callable[[str], None]) -> dict[str, Any]:
    """``{"rms_db", "bias_db", "samples", "partial_rms_db", "partial_samples", "full_rms_db",
    "full_samples", ...}`` of the fitted model of a dynamics take run free (audio rate, its own topology)
    against the measured GR (``opto_fit.closed_loop_validation``; the partial / full figures are the
    partial-release and full-release windows of the trace); ``{"error"}`` when it cannot be evaluated.
    The validated model is the take's gated fit in this topology (:func:`validation_model`: the memory model
    when the gate passes, else the plain fit of the gate), scored as topology evidence; it can differ from
    the shipped release block (see :func:`validation_model`); ``"validated"`` names it ("memory" |
    "plain:<name>"). Cached (keyed with CLOSED_LOOP_CODE and the validated model's signature)."""
    try:
        tr, _, info = opto_torch.build_project_trace(project, tid, None, topology)
        model, label = validation_model(rep)
        parts = [_model_sig(model), label, info["cache_key"], info.get("topology"), "closed_loop", CLOSED_LOOP_CODE]
        res, _ = _rev8_cached(project, "closedloop", parts, refit,
                              lambda: dict(opto_torch.of.closed_loop_validation(model, tr, info["probe_wav"]),
                                           validated=label),
                              log, f"closed-loop validation {tid} ({info.get('topology')}, {label})")
        return res
    except Exception as exc:  # noqa: BLE001 - the decision then has no data for this take
        return {"error": f"{type(exc).__name__}: {exc}"}


def validation_model(rep: dict[str, Any]) -> tuple[Any, str]:
    """``(model, label)`` of the fit that the topology decision validates: the take's gated fit in this
    topology, scored as topology evidence. It is the shipped release except when the gate fails and the
    reference take has the same behaviour: ``assemble_release_behaviours`` then ships the reference model's
    release block instead of the take's plain fit. The memory model (``rep["model"]``, label "memory") when the finalize gate
    (:func:`gate_memory_fit`) passes; otherwise the gate's plain fit, built like the delivered release
    block (``_plain_block`` of ``rep["plain"][name]["params"]``, applied to the fitted model by
    ``model._resolve_block``, the function ``behaviour_params`` renders a behaviour block with), label
    "plain:<name>". Without a plain fit the memory model is all there is (label "memory")."""
    from .model import _resolve_block
    model = rep["model"]
    gate = gate_memory_fit(rep)
    if gate["passed"] or not gate.get("plain"):
        return model, "memory"
    name = gate["plain"]
    return _resolve_block(model, _plain_block(rep["plain"][name]["params"])), f"plain:{name}"


CLOSED_LOOP_CODE = "cl-plain-3"  # bump when closed_loop_validation changes (cl-units-1: the units fix of
                                   # Revision 10 QC; cl-partial-2: partial / full release figures; cl-plain-3:
                                   # the model that would ship is validated, and the per-carrier dynamics trace)
TOPO_MIN_RELATIVE = 0.15        # the winner's closed-loop GR RMSE is at least 15 % lower ...
TOPO_MIN_DB = 0.02              # ... and at least 0.02 dB lower than the other topology's (user, 2026-12-05:
                                # 0.1 dB was almost never met when both fits are good); the held-out
                                # closed-loop RMSE must also favour the winner when both topologies have one
TOPO_PARTIAL_MIN_S = 4.0        # seconds (1 ms grid) of partial-release samples needed for them to decide ...
TOPO_WHOLE_TOL_DB = 0.02        # ... provided the winner's whole-take RMSE is not worse by more than this and
                                # its held-out RMSE is not worse at all (2026-12-08: on the synthetic opto
                                # units the partial releases favour feed-forward by ~30 % whatever the truth,
                                # and only the held-out figure disagrees on the feedback one)
                                # (a feedback loop and a feed-forward compressor are the same machine while the
                                # output stays above threshold; they differ on releases that end still
                                # compressing, which the whole take dilutes, so those windows decide)


def topology_dynamic_rmse(by_topology: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Mean closed-loop validation GR RMSE (dB) per topology over the dynamics takes that have one in BOTH
    topologies: ``{"feedforward": x | None, "feedback": x | None, "takes": [ids], "holdout": {"feedforward":
    x | None, "feedback": x | None}, "partial": {"feedforward": x | None, "feedback": x | None, "samples":
    n}}``. ``holdout`` is the mean held-out RMSE over the same takes, set only when every one of them has a
    held-out figure in both topologies. ``partial`` is, per topology, the sample-weighted RMS (square root
    of the pooled mean square) of ``partial_rms_db`` over the takes that have it (and samples) in both
    topologies, and ``samples`` the pooled count (1 ms grid; the smaller of the two topologies)."""
    def ok(f: dict[str, Any], tid: str, key: str = "rms_db") -> Optional[float]:
        for r in f.get("records") or []:
            if str(r.get("take")) == tid and not r.get("error"):
                v = (r.get("closed_loop") or {}).get(key)
                return float(v) if v is not None else None
        return None
    ids = []
    for t in ("feedforward", "feedback"):
        for r in (by_topology.get(t) or {}).get("records") or []:
            if str(r.get("take")) not in ids:
                ids.append(str(r.get("take")))
    both = [i for i in ids if all(ok(by_topology.get(t) or {}, i) is not None for t in ("feedforward", "feedback"))]
    out: dict[str, Any] = {"feedforward": None, "feedback": None, "takes": both,
                           "holdout": {"feedforward": None, "feedback": None},
                           "partial": {"feedforward": None, "feedback": None, "samples": 0}}
    for t in ("feedforward", "feedback"):
        if both:
            out[t] = float(np.mean([ok(by_topology[t], i) for i in both]))
    if both and all(ok(by_topology[t], i, "holdout_rms_db") is not None
                    for t in ("feedforward", "feedback") for i in both):
        for t in ("feedforward", "feedback"):
            out["holdout"][t] = float(np.mean([ok(by_topology[t], i, "holdout_rms_db") for i in both]))

    def cl(t: str, tid: str) -> dict[str, Any]:
        for r in (by_topology.get(t) or {}).get("records") or []:
            if str(r.get("take")) == tid and not r.get("error"):
                return r.get("closed_loop") or {}
        return {}
    pt = [i for i in both if all(cl(t, i).get("partial_rms_db") is not None
                                 and int(cl(t, i).get("partial_samples") or 0) > 0
                                 for t in ("feedforward", "feedback"))]
    if pt:
        for t in ("feedforward", "feedback"):
            n = [int(cl(t, i)["partial_samples"]) for i in pt]
            ms = [float(cl(t, i)["partial_rms_db"]) ** 2 for i in pt]
            out["partial"][t] = float(math.sqrt(sum(a * b for a, b in zip(n, ms)) / sum(n)))
        out["partial"]["samples"] = min(sum(int(cl(t, i)["partial_samples"]) for i in pt)
                                        for t in ("feedforward", "feedback"))
    return out


def decide_topology(declared: str, static_rmse: dict[str, Optional[float]],
                    dynamic: Optional[dict[str, Any]], static_best: Optional[str] = None) -> dict[str, Any]:
    """The topology block (summary.json ``topology``): ``value`` (feedforward | feedback), ``source``
    (declared | detected | ambiguous), ``static_rmse`` / ``dynamic_rmse`` {feedforward, feedback},
    ``margin`` and ``reason``, plus ``partial_rmse`` {feedforward, feedback, seconds} (the partial-release
    figures of ``topology_dynamic_rmse``, reported for every source) and ``evidence``
    (``partial_release`` | ``whole_take`` | None: what a ``detected`` value rests on).

    Declared: the declaration. Auto, first rule (partial release): when both topologies have partial-release
    GR RMSE figures over at least TOPO_PARTIAL_MIN_S (4 s) of samples, they decide with the thresholds below
    (TOPO_MIN_RELATIVE and TOPO_MIN_DB) provided the winner's whole-take closed-loop RMSE is not worse than
    the other's by more than TOPO_WHOLE_TOL_DB and, when both topologies have a held-out figure, its
    held-out RMSE is not worse than the other's; the whole take dilutes the few seconds that tell the
    topologies apart (they are equivalent while the output stays above threshold). Otherwise the whole-take
    rule: feedback when its closed-loop dynamics validation GR RMSE is at
    least TOPO_MIN_RELATIVE (15 %) and TOPO_MIN_DB (0.02 dB) lower than feed-forward's and, when both
    topologies have a held-out figure, its held-out RMSE is lower too; feed-forward on the reverse rule;
    otherwise ``ambiguous`` and the value stays feedforward (also with no dynamic
    data to decide on). ``static_best`` is the topology whose static fit was better (the take analysis'
    ``topology_static_best``); when an ambiguous auto decision keeps feed-forward although the static fit
    preferred feedback, the reason says so (``static_preferred`` in the block)."""
    dyn = {k: (dynamic or {}).get(k) for k in ("feedforward", "feedback")}
    out: dict[str, Any] = {"value": "feedforward", "source": "ambiguous",
                           "static_rmse": {k: (None if static_rmse.get(k) is None else float(static_rmse[k]))
                                           for k in ("feedforward", "feedback")},
                           "dynamic_rmse": dyn, "dynamic_takes": list((dynamic or {}).get("takes") or []),
                           "holdout_rmse": dict((dynamic or {}).get("holdout") or {"feedforward": None,
                                                                                    "feedback": None}),
                           "margin": None, "reason": "", "static_preferred": static_best,
                           "partial_rmse": {"feedforward": None, "feedback": None, "seconds": 0.0},
                           "evidence": None}
    pa = (dynamic or {}).get("partial") or {}
    if pa.get("feedforward") is not None and pa.get("feedback") is not None:
        out["partial_rmse"] = {"feedforward": float(pa["feedforward"]), "feedback": float(pa["feedback"]),
                               "seconds": float(pa.get("samples") or 0) * 0.001}
    pref_fb = (" The static fit preferred feedback, which the dynamics do not confirm; if the unit is a "
               "feedback design (LA-2A, LA-3A, other opto levelers), declare feedback."
               if declared == "auto" and static_best == "feedback" else "")
    both = dyn["feedforward"] is not None and dyn["feedback"] is not None
    if both:
        ff, fb = float(dyn["feedforward"]), float(dyn["feedback"])
        lo, hi = min(ff, fb), max(ff, fb)
        out["margin"] = {"winner": "feedback" if fb < ff else "feedforward" if ff < fb else None,
                         "db": hi - lo, "relative": (hi - lo) / hi if hi > 0 else 0.0}
    if declared in ("feedforward", "feedback"):
        out.update(value=declared, source="declared", reason=f"declared in the questionnaire ({declared})")
        return out
    if not both:
        out["reason"] = ("no dynamic fit of both topologies to decide on (no dynamics take, or fitting off / "
                         "failed); feed-forward kept." + pref_fb)
        return out
    m = out["margin"]
    pr = out["partial_rmse"]
    if pr["feedforward"] is not None and pr["seconds"] >= TOPO_PARTIAL_MIN_S - 1e-9:
        pff, pfb = float(pr["feedforward"]), float(pr["feedback"])
        plo, phi = min(pff, pfb), max(pff, pfb)
        pwin = "feedback" if pfb < pff else "feedforward" if pff < pfb else None
        pdb, prel = phi - plo, ((phi - plo) / phi if phi > 0 else 0.0)
        if pwin and prel >= TOPO_MIN_RELATIVE and pdb >= TOPO_MIN_DB:
            pother = "feedforward" if pwin == "feedback" else "feedback"
            hop = out["holdout_rmse"]
            has_hop = hop.get("feedforward") is not None and hop.get("feedback") is not None
            worse = float(dyn[pwin]) - float(dyn[pother])
            ho_worse = (float(hop[pwin]) - float(hop[pother])) if has_hop else 0.0
            head = (f"partial-release closed-loop GR RMSE FF {pff:.3f} dB, FB {pfb:.3f} dB "
                    f"({pr['seconds']:.1f} s of releases that end still compressing) favours {pwin} by "
                    f"{pdb:.3f} dB ({prel * 100:.0f} %); whole-take FF {ff:.3f} dB, FB {fb:.3f} dB")
            if has_hop:
                head += f", held-out FF {float(hop['feedforward']):.3f} dB, FB {float(hop['feedback']):.3f} dB"
            if worse <= TOPO_WHOLE_TOL_DB + 1e-12 and ho_worse <= 1e-12:
                out.update(value=pwin, source="detected", evidence="partial_release",
                           reason=head + f" (the winner is not worse by more than {TOPO_WHOLE_TOL_DB:g} dB "
                                         "on the whole take, nor worse held-out)")
            else:
                # the partial evidence points at pwin but the whole-take / held-out guard vetoes it: the
                # evidence conflicts, so do not let the whole-take rule detect the other topology
                out["reason"] = (head + f"; the whole-take RMSE is worse for {pwin} by more than "
                                 f"{TOPO_WHOLE_TOL_DB:g} dB or its held-out RMSE is worse, so the evidence "
                                 "conflicts; feed-forward kept, "
                                 "declare the topology to settle it." + pref_fb)
            return out
    ho = out["holdout_rmse"]
    has_ho = ho.get("feedforward") is not None and ho.get("feedback") is not None
    big = bool(m["winner"]) and m["relative"] >= TOPO_MIN_RELATIVE and m["db"] >= TOPO_MIN_DB
    other = "feedforward" if m["winner"] == "feedback" else "feedback"
    ho_ok = (not has_ho) or (bool(m["winner"]) and float(ho[m["winner"]]) < float(ho[other]))
    if big and ho_ok:
        ho_txt = (f"; held-out {float(ho[m['winner']]):.3f} against {float(ho[other]):.3f} dB" if has_ho else "")
        out.update(value=m["winner"], source="detected", evidence="whole_take",
                   reason=f"{m['winner']} closed-loop GR RMSE is {m['db']:.3f} dB ({m['relative'] * 100:.0f} %) "
                          f"lower{ho_txt}")
    elif big:
        out["reason"] = (f"closed-loop GR RMSE FF {ff:.3f} dB, FB {fb:.3f} dB favours {m['winner']}, but the "
                         f"held-out RMSE (FF {float(ho['feedforward']):.3f} dB, FB {float(ho['feedback']):.3f} dB) "
                         f"does not; feed-forward kept, declare the topology to settle it." + pref_fb)
    else:
        out["reason"] = (f"closed-loop GR RMSE FF {ff:.3f} dB, FB {fb:.3f} dB: the margin ({m['db']:.3f} dB, "
                         f"{m['relative'] * 100:.0f} %) is below {TOPO_MIN_RELATIVE * 100:.0f} % or "
                         f"{TOPO_MIN_DB:g} dB; feed-forward kept, declare the topology to settle it." + pref_fb)
    if out["source"] == "ambiguous" and pr["feedforward"] is not None and pr["feedback"] is not None:
        # the partial-release figures did not decide (too short or below the thresholds): say what they show
        pff, pfb = float(pr["feedforward"]), float(pr["feedback"])
        plo, phi = min(pff, pfb), max(pff, pfb)
        if phi > 0 and pff != pfb:
            out["reason"] += (f" Partial releases ({pr['seconds']:.1f} s): FF {pff:.3f} dB, FB {pfb:.3f} dB, "
                              f"{'feedback' if pfb < pff else 'feed-forward'} better by {phi - plo:.3f} dB "
                              f"({(phi - plo) / phi * 100:.0f} %), not enough to decide.")
    return out


def topology_section(info: dict[str, Any]) -> str:
    """The report section "Topology" (marked with the source: declared / detected / ambiguous)."""
    def f(v: Any) -> str:
        return "-" if v is None else f"{float(v):.3f} dB"
    st, dy, m = info["static_rmse"], info["dynamic_rmse"], info.get("margin")
    rows = [("static RMSE (FF / FB)", f"{f(st.get('feedforward'))} / {f(st.get('feedback'))}"),
            ("dynamic validation GR RMSE (FF / FB)",
             f"{f(dy.get('feedforward'))} / {f(dy.get('feedback'))}" if dy.get("feedforward") is not None
             and dy.get("feedback") is not None else "not fitted in both topologies")]
    ho = info.get("holdout_rmse") or {}
    if ho.get("feedforward") is not None and ho.get("feedback") is not None:
        rows.append(("held-out validation GR RMSE (FF / FB)", f"{f(ho['feedforward'])} / {f(ho['feedback'])}"))
    pr = info.get("partial_rmse") or {}
    if pr.get("feedforward") is not None and pr.get("feedback") is not None:
        rows.append(("partial-release GR RMSE (FF / FB)",
                     f"{f(pr['feedforward'])} / {f(pr['feedback'])} over {float(pr.get('seconds') or 0):.1f} s"))
    if info.get("evidence"):
        rows.append(("decided on", {"partial_release": "partial-release windows",
                                    "whole_take": "whole take"}.get(info["evidence"], str(info["evidence"]))))
    if m:
        rows.append(("margin", f"{m['db']:.3f} dB, {m['relative'] * 100:.0f} % lower for "
                     f"{m['winner'] or 'neither'} (whole take)"))
    body = "".join(f"<tr><th>{html_escape(k)}</th><td>{html_escape(v)}</td></tr>" for k, v in rows)
    txt = (f"<p>Topology: <b>{html_escape(info['value'])}</b> ({html_escape(info['source'])}). "
           f"{html_escape(info.get('reason') or '')}</p>")
    note = ("<p class='note'>The static curve of a feedback unit is matched almost exactly by a feed-forward one "
            "with another ratio and knee, so the static RMSE says little about the topology. The dynamics "
            "(closed-loop model against the measured GR of the dynamics take) decide when the topology is "
            "not declared; releases that end still compressing (partial releases) are where the two "
            "topologies differ and decide when there are enough of them. Declare it on the unit setup page when the unit's design is known.</p>")
    if info["source"] == "ambiguous":
        note += ("<p class='note'><b>Ambiguous:</b> feed-forward is kept. Declare the topology on the unit "
                 "setup page (feedback for LA-2A, LA-3A and other opto levelers) and finalize again.</p>")
    return "\n".join(["<h2>Topology</h2>", txt, "<table class='kv'>" + body + "</table>", note])


def _dyn_skip(rows: list[dict[str, Any]], memory: dict[str, Any]) -> dict[str, str]:
    """Dynamics takes at a fixed release (dyn_r<x>) are only fitted when the unit's screen shows memory or
    is inconclusive: ``{take id: reason}`` for the others. With no screen at all nothing is skipped."""
    out: dict[str, str] = {}
    screens = list((memory.get("screens") or {}).values())
    for r in rows:
        if r.get("probe") != "dynamics" or not r.get("ok") or _fit_plan(r)[0] != "fixed":
            continue
        same = [x for x in screens if (x.get("mode") or None) == (r.get("mode") or None)] or screens
        pref = [x for x in same if x.get("release_behaviour") == "fixed"] or same
        verdicts = [x.get("verdict") for x in pref]
        if verdicts and all(v == "none" for v in verdicts):
            out[str(r["id"])] = "the memory screen found no memory, so the fixed release stays plain"
    return out


# ---------------------------------------------------------------------------
# Revision 8: detector, GR distortion, hysteresis and stereo link in the final model
# ---------------------------------------------------------------------------
# Order and why: the release fits (above) run on the reference model's static curve and detector, and
# their cache keys on that static signature. The detector is therefore refined AFTER them, on the final
# model (reference blocks + fitted release behaviours, default behaviour rendered): changing the
# reference model's detector first would change the static signature and invalidate every cached release
# fit, and would need analysis/model.json rewritten. Known limit: a release fitted under the old detector
# is not re-fitted under a new one (the report says so when the detector changed). Then GR distortion
# (reference model + dist_in / dist_out analysis), hysteresis (final model with the new detector; the
# release behaviour is rendered, so a slow release is not counted as hysteresis) and the stereo link.
# Each stage is guarded: a failure becomes a note and never stops the export.

REV8_FIT_VERSION = 2             # bump when the stages below change (invalidates cached results)
HYST_GRID_STEP_DB = 1.0          # coarse h grid of fit_hysteresis (it refines around the minimum)
HYST_REFINE_ITERS = 7
REFINE_BAND = (0.75, 0.90)       # PROGRESS fractions of the whole refine stage
STEREO_LINKS = ("max", "mean", "sum", "independent")


def _model_sig(model: Any) -> int:
    """crc32 of the model dict (the same recipe as opto_fit._static_signature, without importing it)."""
    import zlib
    return zlib.crc32(json.dumps(model.to_dict(), sort_keys=True, default=_jsonable).encode())


def _topo_part(model: Any) -> list:
    """Cache-key part for the topology (the model signature holds it already; this makes it explicit).
    Empty for feed-forward, so the keys of existing feed-forward caches are unchanged."""
    return ["feedback"] if (model.topology == "feedback" or model.sidechain_source == "output") else []


def _file_hash(path: Path) -> str:
    import hashlib
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:16]


def _rev8_cached(project: Path, kind: str, parts: list, refit: bool, run: Callable[[], Any],
                 log: Callable[[str], None], label: str) -> tuple[dict[str, Any], bool]:
    """``(result, was_cached)``. The result of ``run()`` is stored as JSON (never pickle) in
    ``<project>/cache/fits/rev8_<kind>_<key>.json`` keyed by the full input list ``parts`` (static
    signature, analysis hash, form, version ...) and REV8_FIT_VERSION; a corrupt or foreign entry is
    ignored and recomputed. Cached and fresh results are the same JSON round trip."""
    import hashlib
    key = hashlib.sha1(repr([REV8_FIT_VERSION, kind] + parts).encode()).hexdigest()
    path = project / "cache" / "fits" / f"rev8_{kind}_{key[:20]}.json"
    if path.exists() and not refit:
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            if (isinstance(d, dict) and d.get("key") == key and d.get("version") == REV8_FIT_VERSION
                    and isinstance(d.get("result"), dict)):
                log(f"  {label}: cached")
                return d["result"], True
        except (OSError, ValueError):
            pass
    res = json.loads(json.dumps(_clean(run()), default=_jsonable))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"version": REV8_FIT_VERSION, "key": key, "result": res}), encoding="utf-8")
    tmp.replace(path)
    return res, False


def _rev8_take(project: Path, rows: list[dict[str, Any]], probe: str, name: str,
               pred: Optional[Callable[[dict[str, Any]], bool]] = None
               ) -> tuple[Optional[dict[str, Any]], str]:
    """``(row, note)``: the first analysed ok take of the probe kind (row None with the reason when there
    is none: not planned / not recorded / failed)."""
    cand = [r for r in rows if r.get("probe") == probe and (pred is None or pred(r))]
    if not cand:
        return None, f"not measured: no {name} take in the project"
    good = [r for r in cand if r.get("ok") and r.get("analysis")]
    if good:
        return good[0], ""
    r = cand[0]
    why = "; ".join(str(x) for x in (r.get("reasons") or [])) or str(r.get("status", "not analysed"))
    return None, f"not measured: take {r.get('id')} is {r.get('status')} ({why})"


def _rev8_probe_files(project: Path, row: dict[str, Any]) -> tuple[Path, Path]:
    tj = _read_json(project / "takes" / str(row["folder"]) / "take.json")
    return resolve_take_path(project, tj["probe_wav"]), resolve_take_path(project, tj["probe_manifest"])


def _rev8_detector(project: Path, model: Any, row: dict[str, Any], refit: bool,
                   log: Callable[[str], None]) -> tuple[Any, dict[str, Any]]:
    import dataclasses
    from . import detector_probe as dp
    from .model import UniversalCompressor
    adir = project / row["analysis"]
    res = _read_json(adir / "detector.json")
    probe, man_path = _rev8_probe_files(project, row)
    manifest = _read_json(man_path)
    audio, sr = read_wav(probe)
    x = audio[:, :1].astype(np.float64)
    rates = res.get("rates") or []

    def run() -> dict[str, Any]:
        memo: dict[str, np.ndarray] = {}

        def simulate(params: dict[str, Any]) -> np.ndarray:
            m = dataclasses.replace(model, **params)
            _, gr = UniversalCompressor(m, sr, 1).process(x, record_gr=True)
            g = np.asarray(gr, dtype=np.float64)[:, 0]
            memo[json.dumps(params, sort_keys=True)] = dp.transfer_from_gr(g, manifest, sr)
            return g

        fit = dp.fit_detector(simulate, res, manifest=manifest)
        applied = dict(fit["best"]["params"]) if fit["improved"] else {}
        h_cur = memo["{}"]
        h_fin = memo[json.dumps(applied, sort_keys=True)]
        table = []
        for i, r in enumerate(rates):
            if not r.get("valid"):
                continue
            row_t = {"rate_hz": r["rate_hz"], "meas_mag": r.get("mag"), "meas_phase_deg": r.get("phase_deg"),
                     "model_mag": float(abs(h_cur[i])), "model_phase_deg": float(np.degrees(np.angle(h_cur[i])))}
            if applied:
                row_t.update(fit_mag=float(abs(h_fin[i])), fit_phase_deg=float(np.degrees(np.angle(h_fin[i]))))
            table.append(row_t)
        return {"fit": {k: fit[k] for k in ("best", "current", "improvement", "improved", "criteria",
                                            "candidates")},
                "applied": applied or None, "table": table}

    parts = [_model_sig(model), _file_hash(adir / "detector.json"), _file_hash(man_path), "detector", dp.VERSION] \
        + _topo_part(model)
    out, cached = _rev8_cached(project, "detector", parts, refit, run, log, f"detector fit {row['id']}")
    info = {"measured": True, "take": row["id"], "cached": cached, "valid": True, **out,
            "first_order": res.get("first_order"), "current_detector": {
                "detector": model.detector, "rms_window_ms": model.rms_window_ms,
                "detector_release_ms": model.detector_release_ms}}
    if out.get("applied"):
        model = dataclasses.replace(model, **out["applied"])
        info["note"] = ("the detector was changed to " + ", ".join(f"{k} = {v}" for k, v in out["applied"].items())
                        + "; the release behaviours were fitted under the previous detector")
    else:
        info["note"] = "the current detector is kept (no candidate improved the transfer error enough)"
    return model, info


def _rev8_gr_distortion(project: Path, ref_model: Any, model: Any, row: dict[str, Any], refit: bool,
                        log: Callable[[str], None], refine_dir: Path) -> tuple[Any, dict[str, Any]]:
    import dataclasses
    import tempfile
    from . import gr_distortion_fit as gf
    adir = project / row["analysis"]
    dpath = adir / "distortion.json"
    dist = gf.load_distortion(dpath)
    probe, _ = _rev8_probe_files(project, row)
    dist["probe"] = str(probe)          # the take's own (re-rooted) probe, not the path of the first machine
    bypass = dist.get("bypass") is not None

    def run() -> dict[str, Any]:
        ref, why = None, None
        cache = project / "cache"
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache, prefix="rev8_ref_") as td:
            try:
                ref = gf.reference_analysis(dist, ref_model, td)
            except Exception as exc:  # noqa: BLE001 - the fit then runs without the reference subtraction
                why = f"{type(exc).__name__}: {exc}"
            res = gf.gr_distortion_fit(dist, ref_model, reference=ref)
        res["reference_error"] = why
        return res

    parts = [_model_sig(ref_model), _file_hash(dpath), "gr_distortion", gf.VERSION, bypass] + _topo_part(ref_model)
    res, cached = _rev8_cached(project, "grdist", parts, refit, run, log, f"GR distortion fit {row['id']}")
    refine_dir.mkdir(parents=True, exist_ok=True)
    _write_json(refine_dir / "gr_distortion_fit.json", res)
    mf = res.get("model_fields") or {}
    enabled = bool(mf.get("gr_dist_enabled", res.get("enabled", False)))
    model = dataclasses.replace(
        model, gr_dist_enabled=enabled,
        gr_dist_k2=[float(v) for v in mf.get("gr_dist_k2", [0.0, 0.0])][:2],
        gr_dist_k3=[float(v) for v in mf.get("gr_dist_k3", [0.0, 0.0])][:2],
        gr_dist_dc_hz=float(mf.get("gr_dist_dc_hz", model.gr_dist_dc_hz)))
    chk = res.get("carrier_check") or {}
    info = {"measured": True, "take": row["id"], "cached": cached, "enabled": enabled,
            "method": res.get("method"), "bypass_used": bypass,
            "k2": res.get("k2"), "k3": res.get("k3"), "fit_k2": res.get("fit_k2"), "fit_k3": res.get("fit_k3"),
            "k2_se": res.get("k2_se"), "k3_se": res.get("k3_se"),
            "explained": res.get("explained"), "quad_ratio": res.get("quad_ratio"),
            "quad_rms_dbc": res.get("quad_rms_dbc"),
            "n_steps": res.get("n_steps"), "n_active_steps": res.get("n_active_steps"),
            "n_above_floor": res.get("n_above_floor"), "reasons": res.get("reasons") or [],
            "carriers_hz": res.get("carriers_hz"), "per_carrier": res.get("per_carrier") or {},
            "carrier_check": {k: chk.get(k) for k in ("consistent", "max_relative_spread", "tolerance")} if chk else None,
            "carrier_fallback": bool(res.get("carrier_fallback")),
            "reference_subtracted": bool(res.get("reference_subtracted")),
            "reference_error": res.get("reference_error"), "warnings": res.get("warnings") or [],
            "model_fields": {"gr_dist_enabled": enabled, "gr_dist_k2": list(model.gr_dist_k2),
                             "gr_dist_k3": list(model.gr_dist_k3), "gr_dist_dc_hz": model.gr_dist_dc_hz}}
    info["note"] = ("GR distortion enabled: " if enabled else "GR distortion off: ") + "; ".join(info["reasons"])
    return model, info


def _rev8_hysteresis(project: Path, model: Any, row: dict[str, Any], refit: bool,
                     log: Callable[[str], None]) -> tuple[Any, dict[str, Any]]:
    import dataclasses
    from . import hysteresis_probe as hp
    from .model import UniversalCompressor
    adir = project / row["analysis"]
    res = _read_json(adir / "hysteresis.json")
    probe, man_path = _rev8_probe_files(project, row)
    manifest = _read_json(man_path)
    audio, sr = read_wav(probe)
    x = audio[:, :1].astype(np.float64)

    def run() -> dict[str, Any]:
        def simulate(h: float) -> np.ndarray:
            m = dataclasses.replace(model, hysteresis_db=float(h), hysteresis_fitted=True)
            _, gr = UniversalCompressor(m, sr, 1).process(x, record_gr=True)
            return hp.settled_from_gr(np.asarray(gr, dtype=np.float64), manifest, sr)

        return hp.fit_hysteresis(simulate, res, h_grid=np.arange(0.0, 6.0 + 1e-9, HYST_GRID_STEP_DB),
                                 refine_iters=HYST_REFINE_ITERS)

    parts = [_model_sig(model), _file_hash(adir / "hysteresis.json"), _file_hash(man_path), "hysteresis",
             hp.VERSION, HYST_GRID_STEP_DB, HYST_REFINE_ITERS] + _topo_part(model)
    fit, cached = _rev8_cached(project, "hyst", parts, refit, run, log, f"hysteresis fit {row['id']}")
    sig = bool(fit.get("significant"))
    h = float(fit.get("h_db") or 0.0)
    if sig:
        model = dataclasses.replace(model, hysteresis_db=h, hysteresis_fitted=True)
    st = res.get("staircases") or {}
    info = {"measured": True, "take": row["id"], "cached": cached, "verdict": res.get("verdict"),
            "verdict_reasons": res.get("reasons") or [],
            "width_short_db": res.get("width_short_db"), "width_long_db": res.get("width_long_db"),
            "width_ratio": res.get("width_ratio"),
            "dwell_s": {k: v.get("dwell_s") for k, v in st.items()},
            "apparent_db": float(model.apparent_hysteresis_db),
            "h_db": h, "significant": sig, "applied": bool(sig),
            "error_db": fit.get("error_db"), "error_at_zero_db": fit.get("error_at_zero_db"),
            "improvement": fit.get("improvement"), "criteria": fit.get("criteria"),
            "error_curve": fit.get("error_curve")}
    info["note"] = (f"fitted h = {h:.2f} dB applied" if sig else
                    "not significant: hysteresis_db stays 0 (any up / down difference is explained by the release)")
    return model, info


def _rev8_stereo(project: Path, model: Any, row: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    import dataclasses
    from . import stereo_link_probe as sp
    adir = project / row["analysis"]
    res = _read_json(adir / "stereo_link.json")
    link, amb, valid = res.get("link"), res.get("ambiguous"), res.get("valid", True)
    cls = (res.get("classification") or {}).get("all")
    if (link is None or cls is None) and valid and res.get("cells"):
        # an analysis without the stored classification: classify the stored cells again
        cells = res["cells"]
        preds = {k: np.array([c["pred"][k] for c in cells], dtype=np.float64) for k in sp.CANDIDATES}
        cls = sp.classify(cells, preds)
        link, amb = cls["best"], cls["ambiguous"]
    cls = cls or {}
    default = model.stereo_link
    applied = None
    if valid and link in STEREO_LINKS and not amb:
        model = dataclasses.replace(model, stereo_link=link)
        applied = link
    info = {"measured": True, "take": row["id"], "valid": bool(valid), "detected": link,
            "ambiguous": bool(amb) if amb is not None else None, "applied": applied, "default": default,
            "margin_db": res.get("margin_db", cls.get("margin_db")),
            "confidence": res.get("confidence", cls.get("confidence")),
            "errors": res.get("errors") or cls.get("errors") or {},
            "offsets": res.get("offsets") or cls.get("offsets") or {},
            "classification": {k: {f: v.get(f) for f in ("best", "second", "margin_db", "confidence", "ambiguous")}
                               for k, v in (res.get("classification") or {}).items()},
            "correlation_effect_db": res.get("correlation_effect_db"),
            "reasons": res.get("reasons") or [], "warnings": res.get("warnings") or [],
            "thresholds": res.get("thresholds")}
    if applied:
        info["note"] = f"stereo link set to {applied}"
    elif not valid:
        info["note"] = f"invalid take; the model keeps its default link ({default})"
    else:
        info["note"] = (f"ambiguous (margin {info['margin_db']}); the model keeps its default link ({default})"
                        if amb else f"no link detected; the model keeps its default link ({default})")
    return model, info


def refine_model(project: Path, ref_model: Any, model: Any, rows: list[dict[str, Any]], refit: bool,
                 log: Callable[[str], None], progress: Callable[[str, float, str], None],
                 band: tuple[float, float], refine_dir: Path) -> tuple[Any, dict[str, Any]]:
    """Fit the Revision 8 measurements into ``model`` (see the note above). ``ref_model`` is the reference
    take's model (GR distortion is fitted against it); ``rows`` the take rows of this model's mode.
    Returns ``(model, {"detector", "hysteresis", "gr_distortion", "stereo_link"})`` where each value has
    ``measured`` (a usable take exists), ``note`` and, after a failed stage, ``error``. Never raises."""
    lo, hi = band
    w = hi - lo
    out: dict[str, Any] = {}
    stages = [
        ("detector", "detector response", "detector", lo, lo + 0.35 * w),
        ("gr_distortion", "GR distortion", "distortion", lo + 0.35 * w, lo + 0.40 * w),
        ("hysteresis", "hysteresis", "hysteresis", lo + 0.40 * w, lo + 0.95 * w),
        ("stereo_link", "stereo link", "stereo_link", lo + 0.95 * w, hi),
    ]
    for key, label, probe, f0, f1 in stages:
        pred = (lambda r: (r.get("settings") or {}).get("compressor") != "out") if probe == "distortion" else None
        row, why = _rev8_take(project, rows, probe, "compressor-in distortion" if probe == "distortion" else label, pred)
        if row is None:
            out[key] = {"measured": False, "take": None, "note": why}
            continue
        progress("refine", f0, f"{label} ({row['id']})")
        t0 = time.time()
        try:
            if key == "detector":
                model, info = _rev8_detector(project, model, row, refit, log)
            elif key == "gr_distortion":
                model, info = _rev8_gr_distortion(project, ref_model, model, row, refit, log, refine_dir)
            elif key == "hysteresis":
                model, info = _rev8_hysteresis(project, model, row, refit, log)
            else:
                model, info = _rev8_stereo(project, model, row)
            log(f"{label}: {info.get('note')} ({time.time() - t0:.0f} s)")
        except Exception as exc:  # noqa: BLE001 - a failed stage never stops the export
            msg = f"{type(exc).__name__}: {exc}"
            log(f"{label} failed: {msg}; the model keeps its previous values")
            info = {"measured": True, "take": row["id"], "error": msg,
                    "note": f"the {label} fit failed ({msg}); the model keeps its previous values"}
        out[key] = info
        progress("refine", f1, f"{label} done")
    return model, out


# ---- report sections and the compact summary ----

def _hn(v: Any, nd: int = 2) -> str:
    try:
        return "n/a" if v is None or not math.isfinite(float(v)) else f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return "n/a"


def _label_html(info: dict[str, Any], extra: str = "") -> str:
    import html
    if not info.get("measured"):
        return (f"<p class='note'><span class='badge'>not measured</span>"
                f"{html.escape(str(info.get('note') or 'no take'))}</p>")
    s = f"<p class='note'><span class='badge'>measured</span>take {html.escape(str(info.get('take')))}"
    if info.get("cached"):
        s += " (fit cached)"
    return s + (" - " + extra if extra else "") + "</p>"


def _error_html(info: dict[str, Any]) -> str:
    import html
    return (f"<p class='note'><span class='badge'>failed</span>{html.escape(str(info['error']))}; "
            "the model keeps its previous values.</p>") if info.get("error") else ""


def _jlist(v: Any, sig: int = 4) -> str:
    return json.dumps([float(f"{float(x):.{sig}g}") for x in (v or [])])


def rev8_sections(rev8: dict[str, Any], model: Any) -> str:
    """The four report sections: Detector response, Hysteresis, GR distortion, Stereo link."""
    import html
    esc = html.escape
    h: list[str] = []

    d = rev8["detector"]
    h.append("<h2>Detector response</h2>")
    h.append(_label_html(d))
    h.append(_error_html(d))
    if d.get("measured") and not d.get("error"):
        fit = d.get("fit") or {}
        best, cur = fit.get("best") or {}, fit.get("current") or {}
        fo = d.get("first_order") or {}
        cd = d.get("current_detector") or {}
        fitted = bool(d.get("applied"))
        h.append("<table class='kv'><tr><th>rate Hz</th><th>measured |H|</th><th>measured phase deg</th>"
                 "<th>model |H|</th><th>model phase deg</th>"
                 + ("<th>fitted |H|</th><th>fitted phase deg</th>" if fitted else "") + "</tr>"
                 + "".join(f"<tr><td>{_hn(r['rate_hz'], 2)}</td><td>{_hn(r.get('meas_mag'), 3)}</td>"
                           f"<td>{_hn(r.get('meas_phase_deg'), 1)}</td><td>{_hn(r.get('model_mag'), 3)}</td>"
                           f"<td>{_hn(r.get('model_phase_deg'), 1)}</td>"
                           + (f"<td>{_hn(r.get('fit_mag'), 3)}</td><td>{_hn(r.get('fit_phase_deg'), 1)}</td>"
                              if fitted else "") + "</tr>" for r in d.get("table", []))
                 + "</table>")
        h.append("<p class='note'>|H| and phase are the gain-reduction modulation divided by the level "
                 "modulation (dB / dB) of a 1 kHz carrier modulated by +-1.5 dB at the rates shown; the model "
                 "column is the model (before any detector change) rendered on the same probe.</p>")
        h.append(f"<p>First-order description of the measurement: H0 {_hn(fo.get('h0'), 3)}, "
                 f"tau {_hn(fo.get('tau_ms'), 1)} ms, corner {_hn(fo.get('corner_hz'), 1)} Hz.</p>")
        h.append(f"<p>Fit: current model {esc(json.dumps(cd))} transfer error {_hn(cur.get('error'), 4)} "
                 f"(dB/dB rms); best candidate {esc(json.dumps(best.get('params')))} error "
                 f"{_hn(best.get('error'), 4)}; improvement "
                 f"{_hn(100.0 * float(fit.get('improvement') or 0.0), 0)} % (needs "
                 f"{_hn(100.0 * float((fit.get('criteria') or {}).get('improve_margin', 0.2)), 0)} %). "
                 f"{'The detector of the model was changed.' if fitted else 'The model keeps its detector.'}</p>")
        if fitted and d.get("note"):
            h.append(f"<p class='note'>{esc(d['note'])}.</p>")

    y = rev8["hysteresis"]
    h.append("<h2>Hysteresis</h2>")
    h.append(_label_html(y))
    h.append(_error_html(y))
    h.append(f"<p>Apparent loop of the main-probe staircase (analyser, report only, never applied): "
             f"{_hn(float(model.apparent_hysteresis_db or 0.0), 2)} dB.</p>")
    if y.get("measured") and not y.get("error"):
        dw = y.get("dwell_s") or {}
        h.append("<table class='kv'><tr><th>quantity</th><th>value</th></tr>"
                 f"<tr><td>probe verdict</td><td>{esc(str(y.get('verdict')))}</td></tr>"
                 f"<tr><td>loop width, short dwell ({_hn(dw.get('short'), 2)} s)</td>"
                 f"<td>{_hn(y.get('width_short_db'), 2)} dB</td></tr>"
                 f"<tr><td>loop width, long dwell ({_hn(dw.get('long'), 2)} s)</td>"
                 f"<td>{_hn(y.get('width_long_db'), 2)} dB</td></tr>"
                 f"<tr><td>fitted h</td><td><b>{_hn(y.get('h_db'), 2)} dB</b></td></tr>"
                 f"<tr><td>significant</td><td>{'yes' if y.get('significant') else 'no'}</td></tr>"
                 f"<tr><td>model error at fitted h</td><td>{_hn(y.get('error_db'), 3)} dB rms</td></tr>"
                 f"<tr><td>model error at h = 0</td><td>{_hn(y.get('error_at_zero_db'), 3)} dB rms</td></tr>"
                 f"<tr><td>improvement</td><td>{_hn(100.0 * float(y.get('improvement') or 0.0), 0)} %</td></tr>"
                 f"<tr><td>applied to the model</td><td>{'yes (hysteresis_db)' if y.get('applied') else 'no (hysteresis_db = 0)'}</td></tr>"
                 "</table>")
        h.append("<p class='note'>h is fitted by rendering the full model, with its default release "
                 "behaviour, on the hysteresis probe: a loop that shrinks with the dwell time is a slow "
                 "release, not hysteresis. h is significant at 0.3 dB or more when it lowers the error by "
                 "25 % and 0.05 dB.</p>")
        for r in y.get("verdict_reasons") or []:
            h.append(f"<p class='note'>{esc(str(r))}</p>")

    g = rev8["gr_distortion"]
    h.append("<h2>GR distortion</h2>")
    h.append(_label_html(g, ("compressor-out take used as the bypass reference" if g.get("bypass_used")
                             else "single-take analysis (no compressor-out take)") if g.get("measured") else ""))
    h.append(_error_html(g))
    if g.get("measured") and not g.get("error"):
        h.append("<table class='kv'><tr><th>quantity</th><th>value</th></tr>"
                 f"<tr><td>enabled (default of the GR Distortion switch)</td><td><b>{'on' if g.get('enabled') else 'off'}</b></td></tr>"
                 f"<tr><td>k2 [a, b] applied</td><td>{_jlist(g.get('k2') or [0, 0])}</td></tr>"
                 f"<tr><td>k3 [a, b] applied</td><td>{_jlist(g.get('k3') or [0, 0])}</td></tr>"
                 f"<tr><td>k2 fitted (before the enable decision)</td><td>{_jlist(g.get('fit_k2'))}</td></tr>"
                 f"<tr><td>k3 fitted</td><td>{_jlist(g.get('fit_k3'))}</td></tr>"
                 f"<tr><td>explained fraction of the in-phase harmonics</td><td>{_hn(g.get('explained'), 3)}</td></tr>"
                 f"<tr><td>quadrature residual (relative to the in-phase part)</td><td>{_hn(g.get('quad_ratio'), 3)}"
                 f" ({_hn(g.get('quad_rms_dbc'), 1)} dBc rms)</td></tr>"
                 f"<tr><td>steps (active / above the noise floor)</td><td>{g.get('n_steps')} "
                 f"({g.get('n_active_steps')} / {g.get('n_above_floor')})</td></tr>"
                 f"<tr><td>method</td><td>{esc(str(g.get('method')))}; reference model subtracted: "
                 f"{'yes' if g.get('reference_subtracted') else 'no'}</td></tr></table>")
        for r in g.get("reasons") or []:
            h.append(f"<p class='note'>{esc(str(r))}</p>")
        pc = g.get("per_carrier") or {}
        chk = g.get("carrier_check") or {}
        if pc:
            h.append("<table class='kv'><tr><th>carrier Hz</th><th>k2 [a, b]</th><th>k3 [a, b]</th><th>steps</th></tr>"
                     + "".join(f"<tr><td>{esc(str(f))}</td><td>{_jlist(c['k2'], 3)}</td>"
                               f"<td>{_jlist(c['k3'], 3)}</td><td>{c['n_steps']}</td></tr>"
                               for f, c in pc.items()) + "</table>")
        if chk:
            h.append(f"<p class='note'>Per-carrier check: {'the carriers agree' if chk.get('consistent') else 'the carriers disagree'} "
                     f"(largest relative spread {_hn(chk.get('max_relative_spread'), 2)}, tolerance "
                     f"{_hn(chk.get('tolerance'), 2)})"
                     + ("; only the carriers >= 500 Hz were used" if g.get("carrier_fallback") else "") + ".</p>")
        if g.get("reference_error"):
            h.append(f"<p class='note'><span class='badge'>reference</span>{esc(str(g['reference_error']))}: "
                     "the model's own harmonics were not subtracted.</p>")
        for w_ in g.get("warnings") or []:
            h.append(f"<p class='note'>{esc(str(w_))}</p>")

    s = rev8["stereo_link"]
    h.append("<h2>Stereo link</h2>")
    h.append(_label_html(s))
    h.append(_error_html(s))
    if s.get("measured") and not s.get("error"):
        if s.get("valid"):
            errs = s.get("errors") or {}
            h.append("<table class='kv'><tr><th>quantity</th><th>value</th></tr>"
                     f"<tr><td>detected link</td><td><b>{esc(str(s.get('detected')))}</b></td></tr>"
                     f"<tr><td>margin to the second best</td><td>{_hn(s.get('margin_db'), 2)} dB "
                     f"(ambiguous below {_hn((s.get('thresholds') or {}).get('margin_min_db', 0.5), 2)} dB)</td></tr>"
                     f"<tr><td>confidence</td><td>{_hn(s.get('confidence'), 2)}</td></tr>"
                     f"<tr><td>ambiguous</td><td>{'yes' if s.get('ambiguous') else 'no'}</td></tr>"
                     f"<tr><td>set in the model</td><td>{esc(str(s.get('applied') or 'no: default ' + str(s.get('default'))))}</td></tr>"
                     f"<tr><td>correlated vs uncorrelated GR change</td><td>{_hn(s.get('correlation_effect_db'), 2)} dB</td></tr>"
                     "</table>")
            h.append("<table class='kv'><tr><th>candidate link</th><th>shape error dB rms</th><th>offset dB</th></tr>"
                     + "".join(f"<tr><td>{esc(k)}</td><td>{_hn(v, 3)}</td><td>{_hn((s.get('offsets') or {}).get(k), 2)}</td></tr>"
                               for k, v in errs.items()) + "</table>")
        for r in (s.get("reasons") or []) + (s.get("warnings") or []):
            h.append(f"<p class='note'>{esc(str(r))}</p>")
        h.append(f"<p class='note'>{esc(str(s.get('note') or ''))}.</p>")
    return "\n".join(x for x in h if x)


def rev8_summary(rev8: dict[str, Any]) -> dict[str, Any]:
    """The compact form for summary.json: measured / not measured plus the headline numbers."""
    d, y, g, s = rev8["detector"], rev8["hysteresis"], rev8["gr_distortion"], rev8["stereo_link"]

    def base(i: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {"measured": bool(i.get("measured")), "take": i.get("take"), "note": i.get("note")}
        if i.get("error"):
            out["error"] = i["error"]
        return out
    det = base(d)
    if d.get("measured") and not d.get("error"):
        fit = d.get("fit") or {}
        det.update(improved=bool(fit.get("improved")), applied=d.get("applied"),
                   best=(fit.get("best") or {}).get("params"), error_best=(fit.get("best") or {}).get("error"),
                   error_current=(fit.get("current") or {}).get("error"), improvement=fit.get("improvement"),
                   first_order=d.get("first_order"))
    hys = base(y)
    if y.get("measured") and not y.get("error"):
        hys.update(verdict=y.get("verdict"), apparent_db=y.get("apparent_db"), h_db=y.get("h_db"),
                   significant=y.get("significant"), applied=y.get("applied"), error_db=y.get("error_db"),
                   error_at_zero_db=y.get("error_at_zero_db"), width_short_db=y.get("width_short_db"),
                   width_long_db=y.get("width_long_db"))
    grd = base(g)
    if g.get("measured") and not g.get("error"):
        grd.update(enabled=g.get("enabled"), k2=g.get("k2"), k3=g.get("k3"), fit_k2=g.get("fit_k2"),
                   fit_k3=g.get("fit_k3"), explained=g.get("explained"), quad_ratio=g.get("quad_ratio"),
                   method=g.get("method"), bypass_used=g.get("bypass_used"),
                   reference_subtracted=g.get("reference_subtracted"),
                   carriers_consistent=(g.get("carrier_check") or {}).get("consistent"))
    ste = base(s)
    if s.get("measured") and not s.get("error"):
        ste.update(valid=s.get("valid"), detected=s.get("detected"), applied=s.get("applied"),
                   default=s.get("default"), ambiguous=s.get("ambiguous"), margin_db=s.get("margin_db"),
                   confidence=s.get("confidence"), errors=s.get("errors"))
    return {"detector": det, "hysteresis": hys, "gr_distortion": grd, "stereo_link": ste}


# ---------------------------------------------------------------------------
# Analogue stereo (Revision 9): the component-tolerance L/R variant of every deliverable model
# ---------------------------------------------------------------------------

ANALOG_TOL_DEFAULT = 0.05
ANALOG_TOL_MIN = 0.005
ANALOG_TOL_MAX = 0.05
ANALOG_SEED_LIMIT = 2 ** 24         # the node stores the seed as float32: below 2**24 it is exact
ANALOG_MARK = ("<!-- analogue-stereo:begin -->", "<!-- analogue-stereo:end -->")
# term -> (label, unit): dB terms show the offset, the others the percentage deviation from 1
ANALOG_LABELS = {
    "threshold_db": ("Threshold offset", "dB"),
    "gr_scale": ("Gain reduction scale (ratio / control path)", "%"),
    "gain_db": ("Output gain offset", "dB"),
    "attack_scale": ("Attack times", "%"),
    "release_scale": ("Release times", "%"),
    "detector_scale": ("Detector time constants", "%"),
    "gr_dist_scale": ("GR distortion amount", "%"),
    "drive_scale": ("Output stage drive", "%"),
    "hyst_scale": ("Hysteresis amount", "%"),
}


def analog_tolerance_value(value: Any) -> float:
    """A tolerance (a fraction, 0.05 = 5 %) clamped to [0.005, 0.05]; a missing value is the default."""
    if value is None:
        return ANALOG_TOL_DEFAULT
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise WizardError(f"analog tolerance must be a number, got {value!r}")
    t = float(value)
    if not math.isfinite(t):
        raise WizardError(f"analog tolerance must be a finite number, got {value!r}")
    return min(ANALOG_TOL_MAX, max(ANALOG_TOL_MIN, t))


def analog_seed_value(value: Any) -> int:
    """A seed: an integer in [0, 2**24) (an integral float such as 5.0 is accepted); else WizardError."""
    ok = not isinstance(value, bool) and isinstance(value, (int, float, np.integer, np.floating))
    if ok and isinstance(value, (float, np.floating)):
        ok = math.isfinite(float(value)) and float(value).is_integer()
    if not ok:
        raise WizardError(f"analog seed must be an integer, got {value!r}")
    s = int(value)
    if not 0 <= s < ANALOG_SEED_LIMIT:
        raise WizardError(f"analog seed must be in [0, {ANALOG_SEED_LIMIT}), got {s}")
    return s


def new_analog_seed(avoid: Optional[int] = None) -> int:
    """A random seed in [0, 2**24), different from ``avoid``."""
    import secrets
    while True:
        s = secrets.randbelow(ANALOG_SEED_LIMIT)
        if s != avoid:
            return s


def _project_analog(project: Path) -> tuple[Optional[float], Optional[int]]:
    """(tolerance, seed) stored in project.json, validated; None for an absent key."""
    pj = project / "project.json"
    if not pj.exists():
        return None, None
    try:
        d = json.loads(pj.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise WizardError(f"{pj}: not valid JSON ({exc})") from exc
    if not isinstance(d, dict):
        return None, None
    tol = d.get("analog_tolerance")
    seed = d.get("analog_seed")
    return (None if tol is None else analog_tolerance_value(tol),
            None if seed is None else analog_seed_value(seed))


def _project_analog_raw(project: Path) -> tuple[Any, Any]:
    """(tolerance, seed) as stored in project.json, unvalidated; None for an absent key or file."""
    pj = project / "project.json"
    if not pj.exists():
        return None, None
    try:
        d = json.loads(pj.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise WizardError(f"{pj}: not valid JSON ({exc})") from exc
    if not isinstance(d, dict):
        return None, None
    return d.get("analog_tolerance"), d.get("analog_seed")


def _store_project_analog(project: Path, tolerance: float, seed: int) -> bool:
    """Write analog_tolerance and analog_seed into an existing project.json (other keys untouched)."""
    pj = project / "project.json"
    if not pj.exists():
        return False
    try:
        d = json.loads(pj.read_text(encoding="utf-8"))
    except ValueError:
        return False
    if not isinstance(d, dict):
        return False
    d["analog_tolerance"], d["analog_seed"] = float(tolerance), int(seed)
    tmp = pj.with_name(pj.name + ".tmp")
    tmp.write_text(json.dumps(d, indent=2), encoding="utf-8")
    os.replace(tmp, pj)
    return True


def _analog_display(term: str, value: float) -> float:
    """The readable value of a stored term: dB for the dB terms, the deviation from 1 in % otherwise."""
    return float(value) if ANALOG_LABELS[term][1] == "dB" else 100.0 * (float(value) - 1.0)


def analog_summary(model: Any) -> dict[str, Any]:
    """The compact analogue stereo summary of a model: tolerance, seed, the stored offsets and the
    readable per-term L / R values (dB or %)."""
    from .model import ANALOG_NEUTRAL, ANALOG_TERMS
    off = model.analog_offsets or {}
    terms = []
    for t in ANALOG_TERMS:
        if "L" in off and "R" in off:
            lv = _analog_display(t, off["L"].get(t, ANALOG_NEUTRAL[t]))
            rv = _analog_display(t, off["R"].get(t, ANALOG_NEUTRAL[t]))
        else:
            lv = rv = 0.0
        terms.append({"term": t, "label": ANALOG_LABELS[t][0], "unit": ANALOG_LABELS[t][1],
                      "L": round(lv, 4), "R": round(rv, 4)})
    return {"tolerance": float(model.analog_tolerance), "seed": int(model.analog_seed),
            "has_offsets": bool(off), "default_on": bool(model.analog_stereo),
            "offsets": off, "terms": terms}


def analog_section(summ: dict[str, Any]) -> str:
    """The report section "Analogue stereo", wrapped in markers so the analog-stereo command can
    replace it."""
    rows = "".join(f"<tr><td>{html_escape(t['label'])}</td><td>{t['L']:+.2f} {t['unit']}</td>"
                   f"<td>{t['R']:+.2f} {t['unit']}</td></tr>" for t in summ["terms"])
    return "\n".join([
        ANALOG_MARK[0], "<h2>Analogue stereo</h2>",
        f"<p>Part tolerance <b>{100.0 * summ['tolerance']:.2f} %</b>, seed <b>{summ['seed']}</b>."
        + ("" if summ["has_offsets"] else " No offsets: the variant is empty.") + "</p>",
        "<table class='kv'><tr><th>term</th><th>left (L)</th><th>right (R)</th></tr>" + rows + "</table>",
        "<p class='note'>This variant is off by default in the DSP; the \"Analogue Stereo\" switch turns it on. "
        "L and R are mirrored around the measured model, so their mean is what was measured. dB terms are "
        "offsets, the others are the deviation from the measured value in %.</p>",
        ANALOG_MARK[1]])


def html_escape(s: str) -> str:
    import html
    return html.escape(str(s))


def put_analog_section(report: Path, section: str) -> None:
    """Replace the analogue stereo section of a report, or insert it before the Model heading."""
    from .memory_screen import insert_section
    s = report.read_text(encoding="utf-8")
    a, b = s.find(ANALOG_MARK[0]), s.find(ANALOG_MARK[1])
    if 0 <= a < b:
        report.write_text(s[:a] + section + s[b + len(ANALOG_MARK[1]):], encoding="utf-8")
    else:
        insert_section(report, section)


def _export_model(model: Any, hise_dir: Path, name: str, profile: str, project: Path,
                  log: Callable[[str], None]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The DSP export of one deliverable model (node, headers, README): the entry keys and the
    {"ok", "reason"} verdict. An earlier export is removed first. Shared by finalize and analog-stereo."""
    from .export import write_hise_export
    from .node_format import write_node_json
    if hise_dir.exists():           # never leave the files of an earlier export behind
        shutil.rmtree(hise_dir)
    entry: dict[str, Any] = {}
    try:
        paths = write_hise_export(model, hise_dir, node_name=name, profile=profile)
        node = write_node_json(model, hise_dir / f"{name}.node.json", profile=profile)
        entry["hise"] = _rel(hise_dir, project)
        entry["hise_files"] = sorted(_rel(p, project) for p in [*paths.values(), node])
        entry["node_name"], entry["profile"] = name, profile
        ex = {"ok": True, "reason": None}
    except ValueError as exc:
        ex = {"ok": False, "reason": str(exc)}
        log(f"export refused: {exc}")
    return entry, ex


def _fit_params(model_json: dict[str, Any]) -> dict[str, Any]:
    """A model dict without the analogue stereo fields (what a refit would change)."""
    return {k: v for k, v in model_json.items() if not k.startswith("analog_")}


def analog_stereo(project: Path, tolerance: Optional[float] = None, seed: Optional[int] = None,
                  reroll: bool = False, log: Callable[[str], None] = locked_print) -> dict[str, Any]:
    """Re-apply the analogue stereo variant to the finalized deliverable model(s) and re-export them,
    without analysing or fitting anything."""
    from .analog_stereo import apply_variant
    from .model import load_params, save_params
    if seed is not None and reroll:
        raise WizardError("--seed and --reroll exclude each other")
    deliver = project / "deliverables"
    sj = deliver / "summary.json"
    if not sj.exists():
        raise WizardError("no finalized model: run finalize first (deliverables/summary.json is missing)")
    summary = _read_json(sj)
    entries: list[tuple[str, dict[str, Any]]] = []
    if (summary.get("deliverables") or {}).get("model"):
        entries.append(("model", summary["deliverables"]))
    entries += [(k, v) for k, v in (summary.get("extra_modes") or {}).items() if (v or {}).get("model")]
    entries = [(k, v) for k, v in entries if (project / v["model"]).exists()]
    if not entries:
        raise WizardError("no finalized model: run finalize first (no deliverable model found)")
    models = {k: load_params(project / v["model"]) for k, v in entries}
    first = models[entries[0][0]]
    # project.json values are validated only where they are used, so an explicit --tolerance /
    # --seed / --reroll can repair a bad stored value
    raw_tol, raw_seed = _project_analog_raw(project)
    if tolerance is not None:
        tol = analog_tolerance_value(tolerance)
    else:
        tol = analog_tolerance_value(raw_tol if raw_tol is not None
                                     else (first.analog_tolerance or ANALOG_TOL_DEFAULT))
    if seed is not None:
        new_seed = analog_seed_value(seed)
    else:
        cur_seed = (analog_seed_value(raw_seed) if raw_seed is not None and not reroll else
                    (int(first.analog_seed) if first.analog_offsets else None))
        if reroll or cur_seed is None:
            new_seed = new_analog_seed(avoid=cur_seed)
        else:
            new_seed = cur_seed
    # build every variant and check it in memory before anything is written, so a refusal leaves
    # the deliverables untouched
    variants: dict[str, Any] = {}
    for key, entry in entries:
        model = apply_variant(models[key], tol, new_seed)
        if _fit_params(models[key].to_dict()) != _fit_params(model.to_dict()):
            raise WizardError(f"{entry['model']}: fitted parameters changed; refusing to continue")
        variants[key] = model
    out_models: list[dict[str, Any]] = []
    for key, entry in entries:
        mpath = project / entry["model"]
        model = variants[key]
        save_params(model, mpath)
        summ = analog_summary(model)
        entry["analog_summary"] = summ
        rpath = project / entry["report"] if entry.get("report") else None
        if rpath is not None and rpath.exists():
            try:
                put_analog_section(rpath, analog_section(summ))
            except Exception as exc:    # noqa: BLE001 - a report problem never blocks the export
                log(f"analogue stereo report section failed: {exc}")
        name, profile = entry.get("node_name"), entry.get("profile")
        hise_dir = project / entry["hise"] if entry.get("hise") else \
            deliver / ("hise" + Path(entry["model"]).name[len("model"):-len(".json")])
        if not name or not profile:     # a project finalized before these were recorded
            nodes = sorted(hise_dir.glob("*.node.json")) if hise_dir.is_dir() else []
            nj = _read_json(nodes[0]) if nodes else {}
            name = name or (nodes[0].name[:-len(".node.json")] if nodes else "universal_compressor")
            profile = profile or str(nj.get("profile") or "clone")
        upd, ex = _export_model(model, hise_dir, name, profile, project, log)
        for stale in ("hise", "hise_files"):
            entry.pop(stale, None)
        entry.update(upd)
        entry["export"] = ex
        out_models.append({"model": entry["model"], "export_ok": ex["ok"], "export_reason": ex["reason"]})
    first_entry = entries[0][1]
    summary["analog_summary"] = first_entry["analog_summary"]
    summary["export"] = first_entry["export"]
    _write_json(sj, summary)
    stored = _store_project_analog(project, tol, new_seed)
    log(f"analogue stereo: tolerance {100.0 * tol:.2f} %, seed {new_seed}, {len(entries)} model(s) rewritten")
    return {"tolerance": tol, "seed": new_seed, "project_json_updated": stored, "models": out_models,
            "analog_summary": first_entry["analog_summary"], "params_unchanged": True,
            "export_ok": all(m["export_ok"] for m in out_models),
            "summary": str(sj)}


def cmd_analog_stereo(args: argparse.Namespace) -> int:
    def body(a: argparse.Namespace) -> tuple[int, dict[str, Any]]:
        project = Path(a.project).resolve()
        if not project.is_dir():
            raise WizardError(f"project folder not found: {project}")
        if a.seed is not None and a.reroll:
            raise WizardError("--seed and --reroll exclude each other")
        res = analog_stereo(project, tolerance=a.tolerance, seed=a.seed, reroll=a.reroll)
        print(f"analog-stereo: tolerance {100.0 * res['tolerance']:.2f} %, seed {res['seed']}, "
              f"export {'ok' if res['export_ok'] else 'refused'}")
        return 0, res
    return _execute(args, "analog-stereo", body)


def finalize(project: Path, name: str = "universal_compressor", profile: str = "clone",
             validate: bool = True, validate_seconds: float = 60.0,
             log: Callable[[str], None] = locked_print, fit: bool = True,
             fit_budget_s: Optional[float] = None, device: str = "auto", refit: bool = False,
             progress: Callable[[str, float, str], None] = print_progress
             ) -> tuple[int, dict[str, Any]]:
    import dataclasses
    from .analysis import load_analysis, model_for_topology, model_from_analysis
    from .model import save_params
    from .report import write_report
    t_start = time.time()
    declared = _project_topology(project)       # Revision 10: auto | feedforward | feedback
    budget = default_fit_budget(fit_budget_s)
    deliver = project / "deliverables"
    deliver.mkdir(parents=True, exist_ok=True)
    if (deliver / "fits").is_dir():         # the per-take fit reports are rewritten below (only this folder)
        shutil.rmtree(deliver / "fits", ignore_errors=True)
    for old in deliver.glob("refine*"):     # Revision 8 fit outputs, rewritten below
        if old.is_dir():
            shutil.rmtree(old, ignore_errors=True)
    emit, last_frac = progress, [0.0]

    def progress(stage: str, fraction: float, text: str) -> None:       # never goes backwards
        last_frac[0] = max(last_frac[0], max(0.0, min(1.0, fraction)))
        emit(stage, last_frac[0], text)
    pj = project / "project.json"
    a_tol_stored, a_seed = _project_analog(project)        # validated; a bad value stops the finalize
    a_tol = analog_tolerance_value(a_tol_stored)
    unit = ""
    offered: list[str] = []
    if pj.exists():
        try:
            q = json.loads(pj.read_text(encoding="utf-8")).get("questionnaire") or {}
            unit = str((q.get("unit") or {}).get("name") or "")
            offered = [b for b in ("auto", "opto") if (q.get("release") or {}).get(b)]
        except (ValueError, AttributeError):
            pass

    rows: list[dict[str, Any]] = []
    analysed = 0
    dirs = _take_dirs(project)
    progress("analyse", 0.0, f"{len(dirs)} takes")
    for n_done, d in enumerate(dirs):
        tj = _read_json(d / "take.json")
        row: dict[str, Any] = {"id": tj.get("id"), "folder": d.name, "probe": tj.get("probe"),
                               "mode": _take_mode(d, tj), "reference": _is_reference(project, tj),
                               "settings": _take_settings(d, tj)}
        if not (d / "recorded.wav").exists():
            row.update(status="not_recorded", ok=False, key_results={}, analysis=None,
                       reasons=["not recorded"])
            rows.append(row)
            continue
        if _needs_analysis(project, d, tj):
            log(f"analysing {d.name} ({tj.get('probe')}) ...")
            progress("analyse", 0.3 * n_done / max(len(dirs), 1), f"analysing {d.name} ({tj.get('probe')})")
            try:
                analyze_one(project, d, validate=validate, validate_seconds=validate_seconds, log=log)
                analysed += 1
            except WizardError as exc:
                (d / "analysis").mkdir(exist_ok=True)
                _write_summary(d / "analysis", {"version": 1, "analysis_version": ANALYSIS_VERSION,
                                                "take_id": tj.get("id"),
                                                "probe": tj.get("probe"), "ok": False,
                                                "reasons": [str(exc)], "fields": {},
                                                "warnings": [], "markers": None})
        sj = d / "analysis" / "take_summary.json"
        s = json.loads(sj.read_text(encoding="utf-8")) if sj.exists() else {}
        row.update(status="analysed" if s.get("ok") else "failed", ok=bool(s.get("ok")),
                   key_results=s.get("fields", {}), reasons=s.get("reasons", []),
                   warnings=s.get("warnings", []), markers=s.get("markers"),
                   analysis=_rel(d / "analysis", project))
        rows.append(row)
    progress("analyse", 0.3, "takes analysed")

    from .memory_screen import (behaviours_section, insert_section, modelled_summary,
                                release_memory_section)
    refs = [(d, tj) for d, tj in _reference_takes(project) if (d / "analysis" / "analysis.json").exists()]
    plan_modes = _plan_modes(project)
    refs.sort(key=lambda r: plan_modes.index(_take_mode(*r)) if _take_mode(*r) in plan_modes
              else len(plan_modes))

    # memory fits (every analysed dynamics take, one after the other). A declared topology fits once; auto
    # fits both (feed-forward, then feedback) and the closed-loop validation decides (decide_topology).
    fits: dict[str, Any] = {"records": [], "device": None, "device_name": None, "seconds": 0.0,
                            "available": True, "budget_s": budget, "enabled": bool(fit)}
    topos = [declared] if declared != "auto" else ["feedforward", "feedback"]
    fits_by: dict[str, dict[str, Any]] = {}
    if fit and refs:
        try:
            skip = _dyn_skip(rows, release_memory_section(project, rows, offered)[1])
            span = (0.3, REFINE_BAND[0])
            for j, t in enumerate(topos):
                band = (span[0] + (span[1] - span[0]) * j / len(topos),
                        span[0] + (span[1] - span[0]) * (j + 1) / len(topos))
                if len(topos) > 1:
                    log(f"topology auto: fitting the dynamics as {t}")
                fits_by[t] = dict(fit_release_memory(
                    project, rows, budget, device, log=log, progress=progress, refit=refit, skip=skip,
                    topology=t, fit_sub="_feedback" if (declared == "auto" and t == "feedback") else "",
                    closed_loop=declared == "auto", band=band), enabled=True)
        except Exception as exc:  # noqa: BLE001 - the fit stage must never stop the finalize
            msg = f"memory fitting failed ({type(exc).__name__}: {exc})"
            log(f"{msg}; using the plain / inferred releases")
            dyn = [r for r in rows if r.get("probe") == "dynamics" and r.get("ok")]
            fits = dict(fits, enabled=True, available=False, error=msg, records=_fail_records(dyn, msg))
            fits_by = {}
    elif not fit:
        log("memory fitting skipped (--no-fit)")
    # the topology decision (summary.json "topology", the report section, the models below)
    static_rmse: dict[str, Optional[float]] = {"feedforward": None, "feedback": None}
    static_best: Optional[str] = None
    try:
        if refs:
            st0 = load_analysis(refs[0][0] / "analysis" / "analysis.json").get("static") or {}
            static_rmse = {k: (st0.get(k) or {}).get("rmse_db") for k in static_rmse}
            static_best = st0.get("topology_static_best")
    except (OSError, ValueError, AttributeError):
        pass
    topo_info = decide_topology(declared, static_rmse,
                                topology_dynamic_rmse(fits_by) if declared == "auto" else
                                (topology_dynamic_rmse(fits_by) if len(fits_by) == 2 else None), static_best)
    chosen = topo_info["value"]
    if chosen in fits_by:
        fits = fits_by[chosen]
    log(f"topology: {chosen} ({topo_info['source']}): {topo_info['reason']}")
    progress("fit", REFINE_BAND[0], "fits done" if fits["records"] else "no memory fits")

    deliverables: dict[str, Any] = {}
    export: dict[str, Any] = {"ok": False, "reason": "no analysed reference take"}
    keep = {"" if i == 0 else "_" + _slug(_take_mode(d, tj) or f"ref{i + 1}")
            for i, (d, tj) in enumerate(refs)}
    if refs:        # outputs of modes that are no longer in the plan
        for pth in list(deliver.glob("model_*.json")) + list(deliver.glob("report_*.html")) \
                + [x for x in deliver.glob("hise_*") if x.is_dir()]:
            suffix = pth.name.split(".")[0][len(pth.name.split("_")[0]):]
            if suffix not in keep:
                shutil.rmtree(pth) if pth.is_dir() else pth.unlink()
    memory: dict[str, Any] = {}
    behaviours_first: dict[str, Any] = {}
    nm = {"measured": False, "take": None, "note": "not measured: no analysed reference take"}
    if refs:
        if a_seed is None:      # a new random seed, kept in project.json so a re-run is reproducible
            a_seed = new_analog_seed()
            if not _store_project_analog(project, a_tol, a_seed):
                log("analogue stereo: no project.json, the seed is kept in the model only")
        elif a_tol_stored is None:
            _store_project_analog(project, a_tol, a_seed)
    analog_first: dict[str, Any] = {}
    topology_first: dict[str, Any] = {}
    rev8_first: dict[str, Any] = {k: dict(nm) for k in ("detector", "hysteresis", "gr_distortion", "stereo_link")}
    for i, (d, tj) in enumerate(refs):
        mode = _take_mode(d, tj)
        suffix = "" if i == 0 else "_" + _slug(mode or f"ref{i + 1}")
        res = load_analysis(d / "analysis" / "analysis.json")
        model = model_for_topology(res, chosen)
        if model is None:           # an analysis without the model of this topology (hand-made / stale)
            model = model_from_analysis(res)
            log(f"analysis of {d.name} has no {chosen} model; using its {model.topology} model")
        mode_rows = ([r for r in rows if (r.get("mode") or None) == (mode or None)]
                     if len(refs) > 1 else rows)
        mode_fits = [f for f in fits["records"] if len(refs) == 1 or (f.get("mode") or None) == (mode or None)]
        ref_beh = _take_behaviour(_take_settings(d, tj), tj.get("id"))
        blocks, default, table = assemble_release_behaviours(
            model, tj.get("id"), ref_beh, mode_fits, _fixed_take_model(project, rows, mode, tj.get("id")),
            {x["behaviour"]: f"dynamics take {x['take']} not fitted: {x['reason']}"
             for x in fits.get("skipped", []) if len(refs) == 1 or
             (next((r.get("mode") for r in rows if str(r["id"]) == x["take"]), None) or None) == (mode or None)})
        ref_model = model
        model = dataclasses.replace(model, release_behaviours=blocks, release_default=default)
        n_ref = max(len(refs), 1)
        band = (REFINE_BAND[0] + (REFINE_BAND[1] - REFINE_BAND[0]) * i / n_ref,
                REFINE_BAND[0] + (REFINE_BAND[1] - REFINE_BAND[0]) * (i + 1) / n_ref)
        model, rev8 = refine_model(project, ref_model, model, mode_rows, refit, log, progress, band,
                                   deliver / f"refine{suffix}")
        progress("export", 0.9 + 0.1 * i / max(len(refs), 1), f"model{suffix}, report, DSP export")
        from .analog_stereo import apply_variant
        model = apply_variant(model, a_tol, a_seed)       # the switch default stays off
        mpath = deliver / f"model{suffix}.json"
        save_params(model, mpath)
        res_rep = dict(res, summary=dict(res["summary"], topology=model.topology),
                       static=dict(res["static"], topology=model.topology,
                                   topology_note=f"{model.topology} ({topo_info['source']}); see Topology"))
        if isinstance(res_rep["static"].get(model.topology), dict):
            res_rep["static"]["best"] = res_rep["static"][model.topology]
        rpath = write_report(res_rep, deliver / f"report{suffix}.html", title=unit or None)
        modelled = modelled_summary(mode_fits)
        mem_html, mem = release_memory_section(project, mode_rows, offered, modelled)
        insert_section(rpath, mem_html)
        insert_section(rpath, behaviours_section(table, mode_fits, fits, default))
        try:        # like the Revision 8 sections below, a report problem never blocks the export
            insert_section(rpath, topology_section(topo_info))
            topo_sum = dict(topo_info)
        except Exception as e:      # noqa: BLE001
            log(f"topology report section failed: {e}")
            topo_sum = {"error": str(e)}
        try:        # like the refine stages, a report problem never blocks the export
            insert_section(rpath, rev8_sections(rev8, model))
            rev8_sum = rev8_summary(rev8)
        except Exception as e:      # noqa: BLE001
            log(f"Revision 8 report sections failed: {e}")
            rev8_sum = {"error": str(e)}
        try:
            analog_sum = analog_summary(model)
            put_analog_section(rpath, analog_section(analog_sum))
        except Exception as e:      # noqa: BLE001
            log(f"analogue stereo report section failed: {e}")
            analog_sum = {"error": str(e)}
        beh_summary = {"default": default, "behaviours": table,
                       "fits": [{k: v for k, v in f.items() if k not in ("memory_block", "plain_block")}
                                for f in mode_fits],
                       "device": fits.get("device"), "device_name": fits.get("device_name"),
                       "fit_seconds": fits.get("seconds"), "fit_budget_s": budget,
                       "fit_enabled": fits.get("enabled"), "fit_available": fits.get("available"),
                       "fit_error": fits.get("error"), "skipped": fits.get("skipped", [])}
        if i == 0:
            memory, behaviours_first, rev8_first, analog_first = mem, beh_summary, rev8_sum, analog_sum
            topology_first = topo_sum
        entry: dict[str, Any] = {"model": _rel(mpath, project), "report": _rel(rpath, project),
                                 "reference_take": tj.get("id"), "mode": mode,
                                 "release_behaviours": beh_summary, **rev8_sum,
                                 "analog_summary": analog_sum, "topology": topo_sum}
        upd, ex = _export_model(model, deliver / f"hise{suffix}", name, profile, project, log)
        entry.update(upd)
        entry["export"] = ex
        if i == 0:
            export = ex
        deliverables["model" if i == 0 else f"model{suffix}"] = entry
    if not refs or len(refs) > 1:       # the memory summary covers every mode's screens
        _, memory = release_memory_section(project, rows, offered, modelled_summary(fits["records"]))
    first = deliverables.get("model", {})
    summary = {
        "version": 1, "unit": unit, "project": str(project),
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "deliverables": first, "extra_modes": {k: v for k, v in deliverables.items() if k != "model"},
        "export": export,
        "knob_laws": "not yet implemented",
        "memory": memory,
        "release_behaviours": behaviours_first,
        **rev8_first,
        "analog_summary": analog_first,
        "topology": topology_first or {"value": chosen, "source": topo_info["source"],
                                       "static_rmse": topo_info["static_rmse"],
                                       "static_preferred": topo_info.get("static_preferred"),
                                       "dynamic_rmse": topo_info["dynamic_rmse"], "margin": topo_info["margin"]},
        "takes": rows,
        "all_ok": bool(rows) and all(r["ok"] for r in rows) and bool(refs),
        "finalize_seconds": round(time.time() - t_start, 1),
    }
    _write_json(deliver / "summary.json", summary)
    progress("export", 1.0, "done")
    if not refs:
        return 1, {"summary": str(deliver / "summary.json"), "analysed": analysed,
                   "error": "no analysed reference take; record and analyse the reference take first"}
    return 0, {"summary": str(deliver / "summary.json"), "deliverables": str(deliver),
               "analysed": analysed, "takes": len(rows),
               "takes_ok": sum(1 for r in rows if r["ok"]), "export_ok": export["ok"],
               "export_reason": export["reason"], "all_ok": summary["all_ok"],
               "release_default": behaviours_first.get("default"),
               "behaviours": {r["behaviour"]: {"measured": r["measured"], "gate": r["gate"]}
                              for r in behaviours_first.get("behaviours", [])},
               "fit_device": fits.get("device"), "fit_seconds": fits.get("seconds"),
               "analog_tolerance": a_tol, "analog_seed": a_seed, "analog_summary": analog_first}


def _tree(root: Path, base: Path) -> list[str]:
    return sorted(_rel(p, base) for p in root.rglob("*") if p.is_file())


def cmd_finalize(args: argparse.Namespace) -> int:
    def body(a: argparse.Namespace) -> tuple[int, dict[str, Any]]:
        project = Path(a.project).resolve()
        if not project.is_dir():
            raise WizardError(f"project folder not found: {project}")
        rc, res = finalize(project, name=a.name, profile=a.profile, validate=not a.no_validate,
                           validate_seconds=a.validate_seconds, fit=not a.no_fit,
                           fit_budget_s=a.fit_budget, device=a.device, refit=a.refit)
        if rc != 0:
            raise WizardError(res.get("error", "finalize failed"))
        print(f"finalize: {res['takes_ok']}/{res['takes']} takes ok, {res['analysed']} analysed now; "
              f"export {'ok' if res['export_ok'] else 'refused: ' + str(res['export_reason'])}")
        for f in _tree(project / "deliverables", project):
            print(f"  {f}")
        return 0, res
    return _execute(args, "finalize", body)


# ---------------------------------------------------------------------------
# argparse registration
# ---------------------------------------------------------------------------

def register(sub: Any) -> None:
    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--json", action="store_true",
                       help="print a final machine-readable line: RESULT <json>")

    pl = sub.add_parser("probe-library", help="write the phase-1 probe library (wizard)")
    pl.add_argument("--out", required=True)
    pl.add_argument("--sr", type=int, default=48000)
    pl.add_argument("--force", action="store_true", help="regenerate even if the library is up to date")
    pl.add_argument("--bit-depth", type=int, default=32, choices=(16, 24, 32))
    common(pl)
    pl.set_defaults(func=cmd_probe_library)

    pn = sub.add_parser("plan", help="turn a questionnaire into a take list (wizard)")
    pn.add_argument("--questionnaire", required=True,
                    help="a questionnaire JSON, or a project.json that has a \"questionnaire\" key")
    pn.add_argument("--library", default=None, help="probe library folder (for probe durations)")
    pn.add_argument("--sr", type=int, default=48000, help="sample rate when no --library is given")
    pn.add_argument("--stereo-io", default=None, metavar="0|1",
                    help="the source can play and record two channels (plugin with a stereo main bus, or "
                         "hardware with a second output / input pair); default: the \"stereo_io\" key of "
                         "the project.json / questionnaire file, else 0. With questionnaire channels 2 "
                         "and this set, the plan has the stereo link take")
    pn.add_argument("--out", required=True, help="plan.json to write")
    common(pn)
    pn.set_defaults(func=cmd_plan)

    ms = sub.add_parser("make-session-probes",
                        help="generate the phase-2 probes tailored to the reference model (wizard)")
    ms.add_argument("--model", default=None, help="model.json or analysis.json of the reference take")
    ms.add_argument("--out", default=None, help="output folder (with --project: default "
                    "PROJECT/session_probes, one subfolder per mode when the unit has modes)")
    ms.add_argument("--project", default=None,
                    help="wizard project: use reference_model[_<mode>].json and write "
                         "session_probes/ (per-mode subfolders)")
    ms.add_argument("--pilot-db", type=float, default=None,
                    help="dynamics pilot level in dBFS (default: chosen from the model)")
    ms.add_argument("--sr", type=int, default=48000)
    ms.add_argument("--kinds", default=None,
                    help="comma list of " + ", ".join(SESSION_KINDS) + " (default: "
                         + ",".join(DEFAULT_SESSION_KINDS) + ", plus stereo_link when the project's "
                         "plan.json has a stereo take)")
    ms.add_argument("--carrier-hz", type=float, default=4000.0)
    ms.add_argument("--bit-depth", type=int, default=32, choices=(16, 24, 32))
    common(ms)
    ms.set_defaults(func=cmd_make_session_probes)

    ac = sub.add_parser("analyze-calibration",
                        help="measure the gain reduction of the calibration tone (wizard)")
    ac.add_argument("played")
    ac.add_argument("recorded")
    ac.add_argument("--manifest", default=None, help="default: calibration.json next to PLAYED")
    ac.add_argument("--loop", default=None, help="loop_test.json (its loop_gain_db is removed)")
    ac.add_argument("--channel", type=int, default=0)
    ac.add_argument("--out", required=True, help="result JSON")
    common(ac)
    ac.set_defaults(func=cmd_analyze_calibration)

    at = sub.add_parser("analyze-take", help="analyse one recorded take of a wizard project")
    at.add_argument("--project", required=True)
    at.add_argument("--take", required=True, help="the take folder (takes/<NN>_<id>)")
    at.add_argument("--no-validate", action="store_true", help="skip the model-vs-capture validation")
    at.add_argument("--validate-seconds", type=float, default=60.0)
    common(at)
    at.set_defaults(func=cmd_analyze_take)

    fi = sub.add_parser("finalize", help="analyse missing takes and write deliverables/ (wizard)")
    fi.add_argument("--project", required=True)
    fi.add_argument("--name", default="universal_compressor", help="HISE node name")
    fi.add_argument("--profile", default="clone", help="HISE control surface profile")
    fi.add_argument("--no-validate", action="store_true")
    fi.add_argument("--validate-seconds", type=float, default=60.0)
    fi.add_argument("--no-fit", action="store_true",
                    help="do not fit the release memory (opto / auto / programme-dependent fixed); the "
                         "release behaviours are then the reference release or inferred templates")
    fi.add_argument("--fit-budget", type=float, default=None, metavar="S",
                    help=f"wall seconds per variant fit (default ${FIT_BUDGET_ENV} or "
                         f"{FIT_BUDGET_DEFAULT_S:g}); the joint fit gets 2.5x, the plain comparison fits at "
                         "most 20 s")
    fi.add_argument("--refit", action="store_true",
                    help="ignore the fit cache (<project>/cache/fits) and fit everything again")
    fi.add_argument("--device", default="auto", help="fit device: auto (cuda if available), cuda or cpu")
    common(fi)
    fi.set_defaults(func=cmd_finalize)

    an = sub.add_parser("analog-stereo",
                        help="re-roll or re-tune the analogue stereo variant of the finalized model(s) "
                             "and re-export them, without refitting (wizard)")
    an.add_argument("--project", required=True)
    an.add_argument("--tolerance", type=float, default=None, metavar="T",
                    help="part tolerance as a fraction (0.05 = 5 %%), clamped to 0.005-0.05; "
                         "default: the project.json value")
    ag = an.add_mutually_exclusive_group()
    ag.add_argument("--seed", type=int, default=None, metavar="S",
                    help=f"use this seed (an integer in [0, {ANALOG_SEED_LIMIT}))")
    ag.add_argument("--reroll", action="store_true", help="draw a new random seed")
    common(an)
    an.set_defaults(func=cmd_analog_stereo)
