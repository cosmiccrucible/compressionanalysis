"""Batch analysis of multiple front-panel settings."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .analysis import analyze_capture
from .model import CompressorParams


def find_captures(root: str | Path) -> list[Path]:
    root = Path(root)
    found = []
    for d in [root] + [p for p in root.rglob("*") if p.is_dir()]:
        if (d / "probe.wav").exists() and (d / "processed.wav").exists():
            found.append(d)
    # Deduplicate and keep deterministic order.
    return sorted(set(found), key=lambda p: str(p).lower())


def _settings_for(d: Path) -> dict[str, Any]:
    for name in ("settings.json", "capture.json"):
        p = d / name
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
    return {}


def _flatten_settings(s: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in s.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                out[f"{k}.{kk}"] = vv
        elif isinstance(v, (str, int, float, bool)) and v is not None:
            out[k] = v
    return out


_SETTING_ALIASES = {
    "threshold_db": ("threshold_db", "threshold"),
    "knee_db": ("knee_db", "knee"),
    "attack_ms": ("attack_ms", "attack"),
    "release_ms": ("release_ms", "release"),
    "ratio": ("ratio",),
}


def _numeric_pairs(rows: list[dict[str, Any]], key: str, measured: str) -> list[tuple[float, float]]:
    pairs = []
    for r in rows:
        for candidate in _SETTING_ALIASES.get(measured, (key,)):
            if candidate not in r["settings"]:
                continue
            try:
                pairs.append((float(r["settings"][candidate]), float(r["summary"][measured])))
                break
            except (TypeError, ValueError):
                continue
    return pairs


def _control_law(pairs: list[tuple[float, float]]) -> dict[str, Any]:
    if len(pairs) < 2:
        return {"points": len(pairs)}
    x = np.asarray([p[0] for p in pairs])
    y = np.asarray([p[1] for p in pairs])
    order = np.argsort(x)
    x, y = x[order], y[order]
    if np.ptp(x) < 1e-9:
        return {"points": len(pairs)}
    # Linear fit and a simple 3rd-order polynomial.
    a, b = np.polyfit(x, y, 1)
    p3 = np.polyfit(x, y, min(3, len(pairs) - 1))
    lin_pred = a * x + b
    p3_pred = np.polyval(p3, x)
    return {
        "points": len(pairs),
        "linear": {"slope": float(a), "intercept": float(b),
                   "rmse": float(np.sqrt(np.mean((lin_pred - y) ** 2)))},
        "cubic_coeffs": [float(v) for v in p3],
        "cubic_rmse": float(np.sqrt(np.mean((p3_pred - y) ** 2))),
        "requested": [float(v) for v in x],
        "measured": [float(v) for v in y],
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys = set()
    for r in rows:
        keys.update(r["settings"].keys())
    setting_keys = sorted(keys)
    fields = ["capture"] + setting_keys + [
        "measured_topology", "measured_detector", "measured_threshold_db",
        "measured_ratio", "measured_knee_db", "measured_attack_ms",
        "measured_release_ms", "measured_release_mode", "measured_sidechain_filter",
        "measured_stereo_link", "measured_output_stage",
        "validation_corr", "validation_gr_rmse",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            s = r["summary"]
            row = {"capture": r["capture"]}
            for k in setting_keys:
                row[k] = r["settings"].get(k, "")
            row.update({
                "measured_topology": s.get("topology"),
                "measured_detector": s.get("detector"),
                "measured_threshold_db": s.get("threshold_db"),
                "measured_ratio": s.get("ratio"),
                "measured_knee_db": s.get("knee_db"),
                "measured_attack_ms": s.get("attack_ms"),
                "measured_release_ms": s.get("release_ms"),
                "measured_release_mode": s.get("release_mode"),
                "measured_sidechain_filter": s.get("sidechain_filter"),
                "measured_stereo_link": s.get("stereo_link"),
                "measured_output_stage": s.get("output_stage"),
                "validation_corr": r.get("validation", {}).get("output_correlation"),
                "validation_gr_rmse": r.get("validation", {}).get("gr_rmse_db"),
            })
            w.writerow(row)


def _write_html(path: Path, rows: list[dict[str, Any]], laws: dict[str, Any]) -> None:
    setting_keys = sorted({k for r in rows for k in r["settings"]})
    head = "".join(f"<th>{html.escape(k)}</th>" for k in setting_keys)
    body_rows = []
    for r in rows:
        s = r["summary"]
        cells = "".join(f"<td>{html.escape(str(r['settings'].get(k, '')))}</td>" for k in setting_keys)
        body_rows.append(
            "<tr><td>{}</td>{}<td>{}</td><td>{}</td><td>{:.2f}</td><td>{:.2f}</td>"
            "<td>{:.1f}</td><td>{:.1f}</td><td>{:.1f}</td></tr>".format(
                html.escape(r["capture"]), cells, html.escape(str(s.get("topology"))),
                html.escape(str(s.get("detector"))), s.get("threshold_db", 0),
                s.get("ratio", 0), s.get("knee_db", 0), s.get("attack_ms", 0),
                s.get("release_ms", 0)))
    law_rows = []
    for key, law in laws.items():
        if "linear" in law:
            law_rows.append(
                f"<tr><th>{html.escape(key)}</th><td>{law['linear']['slope']:.4f}</td>"
                f"<td>{law['linear']['intercept']:.4f}</td>"
                f"<td>{law['linear']['rmse']:.4f}</td>"
                f"<td>{law['cubic_rmse']:.4f}</td></tr>")
    doc = f"""<!doctype html><html><head><meta charset="utf-8">
<title>CompLens batch</title>
<style>
body {{ background:#0f1117; color:#e6edf5; font:14px/1.5 sans-serif; padding:28px; }}
h1 {{ font-size:24px; }} h2 {{ margin-top:28px; font-size:17px; color:#cfe3ff; }}
table {{ border-collapse:collapse; width:100%; background:#171a21; border:1px solid #2c313c; }}
th,td {{ border-bottom:1px solid #242a34; padding:7px 9px; text-align:left; font-size:13px; }}
th {{ color:#8d99a8; font-weight:500; }} tr:last-child td {{ border-bottom:0; }}
</style></head><body>
<h1>CompLens batch</h1>
<p>{len(rows)} captures. Measured values are next to the requested settings.</p>
<h2>Captures</h2>
<table><thead><tr><th>capture</th>{head}<th>topology</th><th>detector</th>
<th>threshold dB</th><th>ratio</th><th>knee dB</th><th>attack ms</th><th>release ms</th>
</tr></thead><tbody>{''.join(body_rows)}</tbody></table>
<h2>Control laws</h2>
<table><thead><tr><th>setting</th><th>linear slope</th><th>intercept</th>
<th>linear RMSE</th><th>cubic RMSE</th></tr></thead>
<tbody>{''.join(law_rows) if law_rows else '<tr><td colspan="5">No numeric settings matched a measured parameter.</td></tr>'}</tbody></table>
</body></html>"""
    path.write_text(doc, encoding="utf-8")


def run_batch(root: str | Path, out_dir: Optional[str | Path] = None,
              validate: bool = False) -> dict[str, Any]:
    root = Path(root)
    out = Path(out_dir) if out_dir else root / "batch"
    out.mkdir(parents=True, exist_ok=True)
    captures = find_captures(root)
    if not captures:
        raise FileNotFoundError(f"no capture folders with probe.wav and processed.wav under {root}")
    results = []
    for d in captures:
        print(f"analyzing {d}")
        r = analyze_capture(d / "probe.wav", d / "processed.wav",
                            d / "probe.json", validate=validate)
        results.append({
            "capture": str(d.relative_to(root)),
            "settings": _flatten_settings(_settings_for(d)),
            "summary": r["summary"],
            "validation": r.get("validation", {}),
            "analysis": str((out / d.relative_to(root) / "analysis.json")),
        })
        target = out / d.relative_to(root)
        target.mkdir(parents=True, exist_ok=True)
        (target / "analysis.json").write_text(json.dumps(r, indent=2), encoding="utf-8")

    laws = {}
    for setting in sorted({k for r in results for k in r["settings"]}):
        for measured in ("ratio", "threshold_db", "attack_ms", "release_ms", "knee_db"):
            pairs = _numeric_pairs(results, setting, measured)
            if len(pairs) >= 2:
                laws[f"{setting} -> {measured}"] = _control_law(pairs)

    payload = {"version": 1, "kind": "complens_batch", "root": str(root),
               "captures": results, "laws": laws}
    (out / "batch.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_csv(out / "batch.csv", results)
    _write_html(out / "batch.html", results, laws)
    print(f"wrote {out / 'batch.json'}")
    print(f"wrote {out / 'batch.csv'}")
    print(f"wrote {out / 'batch.html'}")
    return payload
