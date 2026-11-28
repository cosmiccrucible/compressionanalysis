"""Generate the files for a 15-minute LA-2A hardware session.

Run from the compressor-lab directory:

    python validation/make_la2a_15min.py
    python validation/make_la2a_15min.py --out ../validation_runs/hardware/la2a_15min

Writes (mono, 48 kHz, float32):

    00_calibration/calibration.wav   1 kHz sine at -18 dBFS RMS (20 s), then 10 s silence
    00_calibration/calibration.json  manifest (alignment markers)
    01_main/probe.wav + probe.json    the LA-2A main probe (static, knee, attack,
                                      release, sidechain, distortion)
    02_dynamics/probe.wav + dynamics.json
                                      a trimmed dynamics probe for opto memory
                                      (fixed input levels -24 / -18 dBFS)
    SESSION.md                        the session plan (copy of
                                      docs/LA2A_15MIN_SESSION.md)

Every file starts and ends with short alignment clicks (complens/markers.py);
`complens check-markers` measures latency and clock drift from them after the
session. Pass --no-markers for the plain files.

See docs/LA2A_15MIN_SESSION.md for the playback order and the settings sheet.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "validation"))

from complens.audio import write_wav  # noqa: E402
from complens.markers import add_markers  # noqa: E402
from complens.dynamics_probe import DynamicsConfig, write_dynamics_probe  # noqa: E402
from complens.signals import write_probe  # noqa: E402
from make_hardware_probes import LA2A  # noqa: E402

SR = 48000

# Trimmed dynamics probe: 2 fixed levels (-24 / -18 dBFS, labelled 6 / 12 dB)
# x 3 burst lengths with 15 s tails, gap test, one burst train, partial steps,
# 30 s random sequence. About 6.6 min.
LA2A_DYNAMICS = dict(
    channels=1,
    durations=(0.2, 2.0, 20.0),
    gaps_s=(0.5, 3.0),
    hard_burst_s=5.0,
    trains=((8, 0.2, 0.3),),
    bed_s=0.0,
    carrier_cells_hz=(),
    random_s=30.0,
)


def calibration_tone(level_db: float = -18.0, tone_s: float = 20.0,
                     silence_s: float = 10.0) -> np.ndarray:
    n = int(round(tone_s * SR))
    t = np.arange(n) / SR
    x = np.sin(2.0 * np.pi * 1000.0 * t) * (10.0 ** (level_db / 20.0)) * math.sqrt(2.0)
    ramp = int(0.01 * SR)
    w = 0.5 - 0.5 * np.cos(np.pi * np.arange(ramp) / ramp)
    x[:ramp] *= w
    x[-ramp:] *= w[::-1]
    return np.concatenate([x, np.zeros(int(round(silence_s * SR)))])[:, None]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(ROOT.parent / "validation_runs" / "hardware" / "la2a_15min"))
    ap.add_argument("--no-markers", action="store_true",
                    help="omit the alignment clicks (default: files carry them)")
    args = ap.parse_args()
    out = Path(args.out)
    markers = not args.no_markers

    cal_dir = out / "00_calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    cal = calibration_tone()
    if markers:
        cal, cal_man = add_markers(cal, None, SR)
        (cal_dir / "calibration.json").write_text(json.dumps(cal_man, indent=2), encoding="utf-8")
    write_wav(cal_dir / "calibration.wav", cal, SR, bit_depth=32)

    _, main_json = write_probe(out / "01_main", LA2A, markers=markers)
    main_s = json.loads(main_json.read_text())["duration"]

    cfg = DynamicsConfig.reduced_preset(**LA2A_DYNAMICS)
    _, _, man = write_dynamics_probe(out / "02_dynamics", cfg, None, markers=markers)
    dyn_s = man["duration"]

    sheet = ROOT / "docs" / "LA2A_15MIN_SESSION.md"
    if sheet.exists():
        shutil.copy2(sheet, out / "SESSION.md")

    cal_s = cal.shape[0] / SR
    total = cal_s + main_s + dyn_s
    print(f"wrote {out}")
    print(f"  00_calibration  {cal_s:6.1f} s")
    print(f"  01_main         {main_s:6.1f} s")
    print(f"  02_dynamics     {dyn_s:6.1f} s")
    print(f"  playback total  {total:6.1f} s ({total / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
