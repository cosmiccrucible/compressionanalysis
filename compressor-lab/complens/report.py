"""Self-contained HTML report with inline SVG charts."""

from __future__ import annotations

import html
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

from .fit import effective_ratio

COLORS = ["#4fc3f7", "#ffb74d", "#81c784", "#e57373", "#ba68c8", "#fff176", "#4db6ac"]


def _esc(s: Any) -> str:
    return html.escape(str(s), quote=True)


def _nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
        return [lo]
    span = hi - lo
    raw = span / max(n, 1)
    mag = 10.0 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        step = m * mag
        if span / step <= n * 1.4:
            break
    start = math.ceil(lo / step) * step
    vals = []
    v = start
    while v <= hi + step * 1e-9 and len(vals) < 32:
        vals.append(round(v, 10))
        v += step
    return vals


class Chart:
    def __init__(self, width: int = 760, height: int = 320,
                 xlog: bool = False, ylog: bool = False):
        self.width = width
        self.height = height
        self.xlog = xlog
        self.ylog = ylog
        self.series: list[dict[str, Any]] = []
        self.hlines: list[tuple[float, str, str]] = []
        self.vlines: list[tuple[float, str, str]] = []
        self.xlim: Optional[tuple[float, float]] = None
        self.ylim: Optional[tuple[float, float]] = None
        self.title = ""
        self.xlabel = ""
        self.ylabel = ""

    def add(self, x: Iterable[float], y: Iterable[float], label: str,
            color: Optional[str] = None, width: float = 2.0,
            dash: Optional[str] = None, alpha: float = 1.0) -> None:
        xs = np.asarray(list(x), dtype=np.float64)
        ys = np.asarray(list(y), dtype=np.float64)
        ok = np.isfinite(xs) & np.isfinite(ys)
        if self.xlog:
            ok &= xs > 0
        if self.ylog:
            ok &= ys > 0
        if not np.any(ok):
            return
        self.series.append({
            "x": xs[ok], "y": ys[ok], "label": label,
            "color": color or COLORS[len(self.series) % len(COLORS)],
            "width": width, "dash": dash, "alpha": alpha,
        })

    def hline(self, y: float, label: str = "", color: str = "#666") -> None:
        self.hlines.append((float(y), label, color))

    def vline(self, x: float, label: str = "", color: str = "#666") -> None:
        self.vlines.append((float(x), label, color))

    def _bounds(self) -> tuple[float, float, float, float]:
        xs = [s["x"] for s in self.series if s["x"].size]
        ys = [s["y"] for s in self.series if s["y"].size]
        if not xs or not ys:
            return 0.0, 1.0, 0.0, 1.0
        x0 = min(float(np.min(v)) for v in xs)
        x1 = max(float(np.max(v)) for v in xs)
        y0 = min(float(np.min(v)) for v in ys)
        y1 = max(float(np.max(v)) for v in ys)
        if self.xlim:
            x0, x1 = self.xlim
        if self.ylim:
            y0, y1 = self.ylim
        if x1 <= x0:
            x1 = x0 + 1.0
        if y1 <= y0:
            y1 = y0 + 1.0
        ypad = (y1 - y0) * 0.08
        y0 -= ypad
        y1 += ypad
        if not self.ylog:
            if y0 > 0 and y0 < (y1 - y0) * 0.2:
                y0 = 0.0
        return x0, x1, y0, y1

    def render(self) -> str:
        x0, x1, y0, y1 = self._bounds()
        left, right, top, bottom = 64, 18, 34, 48
        w = self.width - left - right
        h = self.height - top - bottom
        if w <= 10 or h <= 10:
            return ""

        def tx(v: float) -> float:
            if self.xlog:
                a, b = math.log10(max(x0, 1e-9)), math.log10(max(x1, 1e-9))
                return left + (math.log10(max(v, 1e-9)) - a) / max(b - a, 1e-9) * w
            return left + (v - x0) / max(x1 - x0, 1e-9) * w

        def ty(v: float) -> float:
            if self.ylog:
                a, b = math.log10(max(y0, 1e-9)), math.log10(max(y1, 1e-9))
                return top + h - (math.log10(max(v, 1e-9)) - a) / max(b - a, 1e-9) * h
            return top + h - (v - y0) / max(y1 - y0, 1e-9) * h

        buf: list[str] = []
        buf.append(f'<svg viewBox="0 0 {self.width} {self.height}" '
                   f'xmlns="http://www.w3.org/2000/svg" role="img">')
        buf.append(f'<rect x="0" y="0" width="{self.width}" height="{self.height}" '
                   f'fill="#171a21"/>')
        # grid
        xticks = ([10.0 ** k for k in range(-1, 6)] if self.xlog
                  else _nice_ticks(x0, x1, 6))
        if self.xlog:
            xticks = [v for v in xticks if x0 <= v <= x1]
            if not xticks:
                xticks = [x0, x1]
        yticks = _nice_ticks(y0, y1, 5)
        for v in xticks:
            px = tx(v)
            buf.append(f'<line x1="{px:.2f}" y1="{top}" x2="{px:.2f}" y2="{top+h}" '
                       f'stroke="#2c313c" stroke-width="1"/>')
            lab = f"{v:g}" if abs(v) >= 1 else f"{v:.2f}"
            buf.append(f'<text x="{px:.2f}" y="{top+h+18}" fill="#9aa4b2" '
                       f'font-size="11" text-anchor="middle">{_esc(lab)}</text>')
        for v in yticks:
            py = ty(v)
            buf.append(f'<line x1="{left}" y1="{py:.2f}" x2="{left+w}" y2="{py:.2f}" '
                       f'stroke="#2c313c" stroke-width="1"/>')
            buf.append(f'<text x="{left-8}" y="{py+4:.2f}" fill="#9aa4b2" '
                       f'font-size="11" text-anchor="end">{_esc(f"{v:g}")}</text>')
        buf.append(f'<rect x="{left}" y="{top}" width="{w}" height="{h}" fill="none" '
                   f'stroke="#3a4150" stroke-width="1"/>')
        # zero / reference lines
        for y, lab, col in self.hlines:
            if y0 <= y <= y1:
                py = ty(y)
                buf.append(f'<line x1="{left}" y1="{py:.2f}" x2="{left+w}" y2="{py:.2f}" '
                           f'stroke="{col}" stroke-width="1" stroke-dasharray="4 4"/>')
        for x, lab, col in self.vlines:
            if x0 <= x <= x1:
                px = tx(x)
                buf.append(f'<line x1="{px:.2f}" y1="{top}" x2="{px:.2f}" y2="{top+h}" '
                           f'stroke="{col}" stroke-width="1" stroke-dasharray="4 4"/>')
        # series
        for s in self.series:
            pts = []
            for xv, yv in zip(s["x"], s["y"]):
                if (self.xlog and xv <= 0) or (self.ylog and yv <= 0):
                    continue
                px, py = tx(float(xv)), ty(float(yv))
                if left - 2 <= px <= left + w + 2 and top - 2 <= py <= top + h + 2:
                    pts.append(f"{px:.2f},{py:.2f}")
            if len(pts) < 2:
                continue
            dash = f' stroke-dasharray="{s["dash"]}"' if s["dash"] else ""
            buf.append(f'<polyline points="{" ".join(pts)}" fill="none" '
                       f'stroke="{s["color"]}" stroke-width="{s["width"]}" '
                       f'stroke-linejoin="round" stroke-linecap="round" '
                       f'opacity="{s["alpha"]}"{dash}/>')
        # legend
        lx = left + 8
        ly = top + 12
        for s in self.series:
            buf.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+18}" y2="{ly}" '
                       f'stroke="{s["color"]}" stroke-width="{s["width"]}"/>')
            buf.append(f'<text x="{lx+24}" y="{ly+4}" fill="#c7d0dc" '
                       f'font-size="11">{_esc(s["label"])}</text>')
            ly += 16
        # labels
        buf.append(f'<text x="{left}" y="16" fill="#e6edf5" font-size="13" '
                   f'font-weight="600">{_esc(self.title)}</text>')
        if self.xlabel:
            buf.append(f'<text x="{left+w/2:.1f}" y="{self.height-8}" fill="#9aa4b2" '
                       f'font-size="11" text-anchor="middle">{_esc(self.xlabel)}</text>')
        if self.ylabel:
            buf.append(f'<text x="14" y="{top+h/2:.1f}" fill="#9aa4b2" font-size="11" '
                       f'text-anchor="middle" transform="rotate(-90 14 {top+h/2:.1f})">'
                       f'{_esc(self.ylabel)}</text>')
        buf.append("</svg>")
        return "\n".join(buf)


def _static_chart(r: dict[str, Any]) -> str:
    s = r["static"]
    c = Chart()
    c.title = "Static transfer curve"
    c.xlabel = "Input level (dBFS, detector domain)"
    c.ylabel = "Output level (dBFS)"
    c.add(s["input_db"], s["output_db"], "measured", "#e6edf5", 2.4)
    for key, label, col in (("feedforward", "FF fit", "#4fc3f7"),
                            ("feedback", "FB fit", "#ffb74d")):
        fit = s.get(key)
        if fit and fit.get("fit"):
            xs = [p[0] for p in fit["fit"]]
            ys = [p[1] for p in fit["fit"]]
            c.add(xs, ys, label, col, 1.6,
                  dash="6 4" if key != s["topology"] else None)
    c.hline(s["best"]["threshold_db"], "threshold", "#e57373")
    return c.render()


def _gr_chart(r: dict[str, Any]) -> str:
    s = r["static"]
    c = Chart()
    c.title = "Gain reduction vs input level"
    c.xlabel = "Input level (dBFS, detector domain)"
    c.ylabel = "Gain reduction (dB)"
    c.add(s["up"]["input_db"], s["up"]["gain_reduction_db"], "ascending", "#4fc3f7")
    if s.get("down", {}).get("input_db"):
        c.add(s["down"]["input_db"], s["down"]["gain_reduction_db"], "descending",
              "#ffb74d", 1.6, dash="5 4")
    c.vline(s["best"]["threshold_db"], "threshold", "#e57373")
    return c.render()


def _attack_chart(r: dict[str, Any]) -> str:
    c = Chart()
    c.title = "Attack envelopes"
    c.xlabel = "Time after burst onset (ms)"
    c.ylabel = "Gain reduction (dB)"
    for row in r["attack"]["tests"]:
        curve = row.get("curve")
        if curve:
            c.add(curve["t_ms"], curve["gr_db"], f"{row['duration_ms']} ms")
    return c.render()


def _release_chart(r: dict[str, Any]) -> str:
    c = Chart()
    c.title = "Release / recovery"
    c.xlabel = "Time after burst (ms)"
    c.ylabel = "Gain reduction (dB)"
    for row in r["release"]["tests"]:
        curve = row.get("curve")
        if curve:
            c.add(curve["t_ms"], curve["gr_db"], f"{row['burst_ms']} ms burst")
    return c.render()


def _crest_chart(r: dict[str, Any]) -> str:
    c = Chart()
    c.title = "Detector crest-factor test (same RMS)"
    c.xlabel = "Input crest factor (dB)"
    c.ylabel = "Gain reduction (dB)"
    rows = r["detector"].get("tests", [])
    c.add([x["crest_db"] for x in rows], [x["gr_db"] for x in rows],
          "measured", "#e6edf5", 2.0)
    for x in rows:
        c.add([x["crest_db"]], [x["gr_db"]], x["waveform"], "#4fc3f7", 2.0)
    return c.render()


def _sc_chart(r: dict[str, Any]) -> str:
    c = Chart(xlog=True)
    c.title = "Sidechain frequency response (gain reduction)"
    c.xlabel = "Frequency (Hz)"
    c.ylabel = "GR relative to 1 kHz"
    rows = r["sidechain"].get("tests", [])
    if rows:
        ref = 1.0
        for x in rows:
            if abs(x["freq_hz"] - 1000.0) < 1.0:
                ref = max(x["gr_db"], 1e-6)
        c.add([x["freq_hz"] for x in rows], [x["gr_db"] / ref for x in rows],
              "measured", "#e6edf5", 2.4)
    return c.render()


def _dist_chart(r: dict[str, Any]) -> str:
    c = Chart()
    c.title = "Harmonic distortion vs output level"
    c.xlabel = "Output level (dBFS)"
    c.ylabel = "THD (dB)"
    rows = r["distortion"].get("steps", [])
    if rows:
        c.add([x["output_db"] for x in rows], [x["thd_db"] for x in rows],
              "THD", "#e57373", 2.4)
    return c.render()


def _hyst_chart(r: dict[str, Any]) -> str:
    c = Chart()
    c.title = "Static hysteresis"
    c.xlabel = "Input level (dBFS)"
    c.ylabel = "Gain reduction (dB)"
    s = r["static"]
    c.add(s["up"]["input_db"], s["up"]["gain_reduction_db"], "up", "#4fc3f7", 2.0)
    if s.get("down", {}).get("input_db"):
        c.add(s["down"]["input_db"], s["down"]["gain_reduction_db"], "down",
              "#ffb74d", 2.0)
    return c.render()


def _card(title: str, value: str, sub: str = "") -> str:
    return (f'<div class="card"><div class="k">{_esc(title)}</div>'
            f'<div class="v">{_esc(value)}</div>'
            f'<div class="s">{_esc(sub)}</div></div>')


def _table(rows: list[tuple[str, Any]]) -> str:
    body = "".join(
        f"<tr><th>{_esc(k)}</th><td>{'' if v is None else _esc(v)}</td></tr>"
        for k, v in rows
    )
    return f'<table class="kv">{body}</table>'


def _ratio_text(result: dict[str, Any], digits: int) -> tuple[str, str]:
    """(ratio, note) for the static fit in use. The headline is the input-to-output ratio of the fitted
    curve; a feedback gain computer's own ratio acts on the output inside the loop and is far higher
    (it tends to infinity as the overall slope nears 2:1), so it is only named as the internal figure."""
    s = result["summary"]
    best = result.get("static", {}).get("best") or {}
    internal = float(best.get("ratio", s["ratio"]))
    eff = effective_ratio(best) if best else s.get("ratio_effective")
    topo = str(best.get("topology", s.get("topology", "")))
    if eff is None:
        return f"{internal:.{digits}f} : 1", "static fit (no compression past the knee in the measured range)"
    if topo == "feedback":
        return f"{eff:.{digits}f} : 1", f"input to output; the gain computer inside the feedback loop is {internal:.{digits}f} : 1"
    return f"{eff:.{digits}f} : 1", "static fit, input to output"


def write_report(result: dict[str, Any], path: str | Path,
                 title: Optional[str] = None) -> Path:
    s = result["summary"]
    best_fit = result.get("static", {}).get("best") or {}
    # the fit of the topology in use (finalize may swap static.best for the decided topology)
    s = dict(s, threshold_db=float(best_fit.get("threshold_db", s["threshold_db"])),
             knee_db=float(best_fit.get("knee_db", s["knee_db"])))
    ratio_card, ratio_note = _ratio_text(result, 2)
    ratio_row, _ = _ratio_text(result, 3)
    src = result["source"]
    name = title or Path(str(src["probe"])).parent.name or "compressor"
    date = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    cards = [
        _card("Topology", str(s["topology"]).upper(),
              str(result["static"].get("topology_note")
                  or "static fit only; the topology is decided at finalize")),
        _card("Detector", str(s["detector"]).upper(),
              f"crest score {result['detector']['peak_vs_rms_score']:+.2f}"),
        _card("Threshold", f"{s['threshold_db']:.2f} dB",
              f"{result['static']['domain']}-referenced"),
        _card("Ratio", ratio_card, ratio_note),
        _card("Knee", f"{s['knee_db']:.1f} dB", "soft-knee width"),
        _card("Attack", f"{s['attack_ms']:.1f} ms", "10-90 %"),
        _card("Release", f"{s['release_ms']:.1f} ms",
              f"{s['release_mode']} / auto {result['release']['auto_release_ratio']:.2f}x"),
        _card("Sidechain", str(s["sidechain_filter"]).upper(),
              f"{result['sidechain']['fit'].get('cutoff_hz', 0):.0f} Hz"),
        _card("Stereo", "LINKED" if result["stereo"]["linked"] else "INDEPENDENT",
              result["stereo"]["mode"]),
        _card("Output stage", str(s["output_stage"]).upper(),
              str(s.get("amp_isolation", "measured fingerprint"))),
    ]

    sections = []
    sections.append('<h2>Static gain computer</h2>')
    sections.append(f'<div class="grid2">{_static_chart(result)}{_gr_chart(result)}</div>')
    sections.append(f'<div class="grid2">{_hyst_chart(result)}{_crest_chart(result)}</div>')
    sections.append('<h2>Time domain</h2>')
    sections.append(f'<div class="grid2">{_attack_chart(result)}{_release_chart(result)}</div>')
    sections.append('<h2>Sidechain and distortion</h2>')
    sections.append(f'<div class="grid2">{_sc_chart(result)}{_dist_chart(result)}</div>')

    static_rows = [
        ("domain", result["static"]["domain"]),
        ("threshold", f"{s['threshold_db']:.3f} dB"),
        ("ratio (input to output)", ratio_row),
        *([("gain computer ratio (in the feedback loop)", f"{float(best_fit['ratio']):.3f} : 1")]
          if best_fit.get("topology") == "feedback" and best_fit.get("ratio") is not None else []),
        ("knee", f"{s['knee_db']:.3f} dB"),
        ("makeup", f"{s['makeup_db']:.3f} dB"),
        ("fit RMSE", f"{result['static']['best']['rmse_db']:.3f} dB"),
        ("hysteresis", f"{result['static']['hysteresis_db']:.3f} dB"),
        ("topology margin", f"{result['static']['topology_margin_db']:.3f} dB"),
        ("gain law", result["static"].get("curve", {}).get("method", "measured")),
    ]
    dyn_rows = [
        ("attack (median)", f"{result['attack']['attack_ms']:.2f} ms"),
        ("attack tau", f"{result['attack']['tau_ms']:.2f} ms"),
        ("release (median)", f"{result['release']['release_ms']:.2f} ms"),
        ("release mode", result["release"]["mode"]),
        ("auto-release ratio", f"{result['release']['auto_release_ratio']:.2f}x"),
        ("release memory", f"{result['release'].get('memory_ms', 0):.1f} ms"),
        ("auto depth", f"{result['release'].get('auto_depth', 0):.2f}"),
        ("hold", f"{result['release'].get('hold_ms', 0):.1f} ms"),
    ]
    sc_rows = [
        ("type", result["sidechain"]["fit"].get("type")),
        ("cutoff", f"{result['sidechain']['fit'].get('cutoff_hz', 0):.1f} Hz"),
        ("Q", f"{result['sidechain']['fit'].get('q', 0):.3f}"),
        ("flat-vs-fit RMSE", f"{result['sidechain']['fit'].get('rmse', 0):.4f}"),
    ]
    model = result.get("model", {})
    dist_rows = [
        ("amp isolation", result["summary"].get("amp_isolation")),
        ("output stage", model.get("output_stage", result["distortion"]["output_stage"].get("type"))),
        ("drive", f"{model.get('output_drive', 0):.3f}"),
    ]
    if result.get("bypass"):
        b = result["bypass"]
        dist_rows.append(("bypass output stage", b.get("output_stage", {}).get("type")))
        dist_rows.append(("bypass latency", f"{b['alignment']['delay_samples']:.1f} samples"))
    if result.get("validation", {}).get("available"):
        v = result["validation"]
        seg = v.get("segments", {})
        val_rows = [
            ("output correlation", f"{v['output_correlation']:.5f}"),
            ("output RMSE", f"{v['output_rmse']:.6f}"),
            ("GR RMSE (static)", f"{v.get('gr_rmse_db')} dB"),
            ("GR max error", f"{v.get('gr_max_error_db')} dB"),
            ("attack envelope RMSE", f"{seg.get('attack', {}).get('gr_rmse_db', '-')} dB"),
            ("release envelope RMSE", f"{seg.get('release', {}).get('gr_rmse_db', '-')} dB"),
            ("release shape RMSE", f"{seg.get('release', {}).get('shape_rmse_db', '-')} dB"),
            ("programme RMSE", f"{seg.get('program', {}).get('rmse_db', '-')} dB"),
            ("excerpt", f"{v.get('seconds')} s"
                        f"{' (full probe)' if v.get('full_probe') else ''}"),
        ]
    else:
        val_rows = [("validation", "not run")]

    settings = result.get("settings")
    settings_html = ""
    if settings:
        settings_html = _table([(k, v) for k, v in settings.items()])

    model_json = json.dumps(result["model"], indent=2)
    body = f"""
<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>CompLens - {_esc(name)}</title>
<style>
:root {{ color-scheme: dark; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; padding: 28px; background: #0f1117; color: #e6edf5;
       font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
h1 {{ margin: 0 0 4px; font-size: 26px; letter-spacing: -0.02em; }}
h2 {{ margin: 34px 0 12px; font-size: 17px; color: #cfe3ff;
      border-bottom: 1px solid #2c313c; padding-bottom: 6px; }}
.sub {{ color: #8d99a8; margin-bottom: 22px; }}
.cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(155px, 1fr));
          gap: 10px; margin-bottom: 18px; }}
.card {{ background: #171a21; border: 1px solid #2c313c; border-radius: 8px; padding: 12px; }}
.card .k {{ color: #8d99a8; font-size: 11px; text-transform: uppercase; letter-spacing: .06em; }}
.card .v {{ font-size: 20px; font-weight: 650; margin-top: 2px; }}
.card .s {{ color: #7d8796; font-size: 11px; margin-top: 2px; }}
.grid2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr));
          gap: 12px; }}
svg {{ width: 100%; height: auto; background: #171a21; border: 1px solid #2c313c;
       border-radius: 8px; }}
table.kv {{ border-collapse: collapse; width: 100%; margin: 10px 0 18px;
            background: #171a21; border: 1px solid #2c313c; border-radius: 8px; }}
table.kv th, table.kv td {{ text-align: left; padding: 7px 10px;
            border-bottom: 1px solid #242a34; font-size: 13px; }}
table.kv th {{ color: #8d99a8; font-weight: 500; width: 42%; }}
table.kv tr:last-child th, table.kv tr:last-child td {{ border-bottom: 0; }}
pre {{ background: #171a21; border: 1px solid #2c313c; border-radius: 8px;
       padding: 14px; overflow: auto; font-size: 12px; color: #b9c6d6; }}
.note {{ color: #8d99a8; font-size: 12px; margin-top: 10px; }}
.badge {{ display: inline-block; padding: 2px 7px; border-radius: 999px;
          background: #243247; color: #8ec5ff; font-size: 11px; margin-right: 6px; }}
</style></head><body>
<h1>CompLens analysis</h1>
<div class="sub">{_esc(name)} &nbsp;|&nbsp; {_esc(date)} &nbsp;|&nbsp;
  {_esc(src['sample_rate'])} Hz, {_esc(src['channels'])} ch &nbsp;|&nbsp;
  latency {_esc(src['alignment']['delay_ms'])} ms</div>
<div class="cards">{''.join(cards)}</div>

<h2>Summary</h2>
<div class="grid2">
<div>{_table(static_rows)}</div>
<div>{_table(dyn_rows)}</div>
<div>{_table(sc_rows)}</div>
<div>{_table(dist_rows)}</div>
</div>
<div class="grid2"><div>{_table(val_rows)}</div>
<div>{_table([("probe", src['probe']), ("processed", src['processed'])])}</div></div>
{('<h2>Capture settings</h2>' + settings_html) if settings_html else ''}

{''.join(sections)}

<h2>Model</h2>
<p class="note">This JSON is the interchange format consumed by the HISE
exporters. Values can be edited by hand before generating a module.</p>
<pre>{_esc(model_json)}</pre>

<h2>Method notes</h2>
<p class="note">
<span class="badge">detector domain</span>
Threshold is reported in the domain of the detector. A peak detector's
threshold refers to waveform peak; subtract about 3.01 dB for the equivalent
sine-RMS threshold. A RMS detector is already RMS-referenced.
</p>
<p class="note">
<span class="badge">sidechain</span>
The sidechain shape is inferred from steady-state gain reduction at equal RMS
across frequency. Any fixed audio-path EQ is included in the measurement; use a
bypass or neutral-setting capture to separate it.
</p>
<p class="note">
<span class="badge">amplifier stage</span>
Distortion is reported as a fingerprint. The output-stage fit is only applied
to the model when it can be measured below threshold, so gain-cell and
amplifier distortion are not double counted.
</p>
<p class="note">
<span class="badge">release</span>
Release is fitted as a sum of one or two exponentials. `dual` means a fast and
a slow component are both retained and modelled; `auto` adds a memory state so
the release rate depends on how long the unit was driven; `program` means the
effective time constant changes with gain reduction; `single` means one time
constant was sufficient.
</p>
<p class="note">
<span class="badge">validation</span>
The validation excerpt length is stated above. A 60 s excerpt covers the static
staircase, knee scan, crest tests and attack bursts; use a full-probe validation
to include the release tails and programme-noise section.
</p>
</body></html>
"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(body, encoding="utf-8")
    return p
