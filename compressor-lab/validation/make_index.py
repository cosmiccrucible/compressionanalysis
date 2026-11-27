import html
import json
from pathlib import Path

from run_vst_validation import RUN_ROOT

rows = json.loads((RUN_ROOT / "validation_summary.json").read_text())
headers = list(rows[0].keys())
body = []
for r in rows:
    cells = "".join(
        f"<td>{html.escape(str(r.get(h, '')))}</td>" for h in headers
    )
    link = f'<td><a href="{r["capture"]}/analysis/report.html">report</a></td>'
    body.append(f"<tr>{cells}{link}</tr>")

head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
doc = f"""<!doctype html><html><head><meta charset="utf-8">
<title>CompLens VST3 validation</title>
<style>
body {{ background:#0f1117; color:#e6edf5; font:13px/1.5 sans-serif; padding:28px; }}
table {{ border-collapse:collapse; width:100%; background:#171a21; }}
th,td {{ border-bottom:1px solid #2c313c; padding:6px 8px; text-align:left; }}
th {{ color:#8d99a8; }} a {{ color:#4fc3f7; }}
</style></head><body>
<h1>CompLens VST3 validation</h1>
<p>Real plugin captures analysed by the same probe and model pipeline. Model
validation uses the full probe by default; see the per-segment table in
<a href="validation_report.md">validation_report.md</a>.</p>
<table><thead><tr>{head}<th>report</th></tr></thead>
<tbody>{''.join(body)}</tbody></table>
</body></html>"""
(RUN_ROOT / "index.html").write_text(doc, encoding="utf-8")
print(RUN_ROOT / "index.html")
