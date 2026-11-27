import json

from run_vst_validation import CAPTURES, RUN_ROOT, _summary_row


rows = []
for cap in CAPTURES:
    cid = cap["id"]
    r = json.loads((RUN_ROOT / cid / "analysis" / "analysis.json").read_text())
    rows.append(_summary_row(cid, r, cap["plugin"].name))

(RUN_ROOT / "validation_summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
headers = list(rows[0])
lines = ["# VST3 validation", "",
         "| " + " | ".join(headers) + " |",
         "|" + "|".join(["---"] * len(headers)) + "|"]
for r in rows:
    lines.append("| " + " | ".join(str(r.get(h, "")) for h in headers) + " |")
(RUN_ROOT / "validation_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(RUN_ROOT / "validation_summary.md")
