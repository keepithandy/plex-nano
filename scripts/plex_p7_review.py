"""Render a private, script-free HTML review from matching P7 scores and responses."""
import argparse
import hashlib
from html import escape
import json
from pathlib import Path

from plex_p7_report import CANDIDATES, MAX_REPORT, require, verify
from plex_p7_suite import decode

HEADER = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Plex 7B · Checkpoint comparison</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;max-width:1150px;padding:40px 4% 80px;background:#f5f6f3;
color:#172c36;font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
small{font-weight:700;letter-spacing:.1em;color:#146759}h1{font-size:clamp(28px,5vw,44px);letter-spacing:-.04em;margin:4px 0}
h2{margin:32px 0 6px;font-size:23px}p{margin:4px 0 18px;color:#49616d}
.scroll{overflow:auto;border-radius:10px}table{border-collapse:collapse;text-align:right;width:100%;
background:white;white-space:nowrap}th,td{padding:11px;border-bottom:1px solid #e0e7e6}
thead{font-size:13px;background:#193543;color:#fff}th:first-child{text-align:left}
td:first-of-type{color:#006450;font-weight:700}
meter{width:80px;accent-color:#02735f;vertical-align:middle;margin-right:10px}
label,summary{cursor:pointer}input{accent-color:#006450;width:17px;height:17px;vertical-align:middle}
input:checked~section .unchanged,input:checked~section:not(:has(.different)){display:none}
details{background:white;border:1px solid #d7e0de;
border-radius:9px;margin:7px 0;padding:12px 16px}
summary span{display:inline-block;margin:2px 2px;padding:2px 7px;border-radius:4px;
font-size:13px;font-weight:650}summary b{display:inline-block;min-width:150px}
.good{background:#d9f2e9;color:#075942}.bad{background:#fbe7d9;color:#853014}.na{background:#edf0f0;color:#485760}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,395px),1fr));gap:14px}
article{min-width:0}h3{font-size:15px;margin:16px 0 4px}
pre{padding:14px;margin:6px 0;border-radius:7px;background:#eff3f3;white-space:pre-wrap;
overflow-wrap:anywhere;font:14px/1.55 ui-monospace,Consolas,monospace}
article pre{background:#142b38;color:#e8f6fa}footer{margin-top:26px;overflow-wrap:anywhere;font-size:13px}
</style></head><body><small>PLEX 7B &nbsp; / &nbsp; LOCAL EVALUATION</small>
<h1>Checkpoint comparison</h1>"""


def render(raw, report):
    meta, cases, groups = verify(raw)
    require(report["input_sha256"] == hashlib.sha256(raw).hexdigest(), "Different raw report")
    require(report["dataset_sha256"] == meta["dataset_sha256"]
            and report["generation_revision"] == meta["revision"]
            and report.get("profile", "standard") == meta.get("profile", "standard"),
            "Score identity mismatch")
    stats = report["candidates"]
    labels = {key: "Base" if step is None else f"Step {step}" for key, step in CANDIDATES.items()}
    out = [HEADER, f'<p>{escape(report["suite"])} · {escape(meta.get("profile", "standard"))}'
           f' · {len(cases)} tasks · {len(groups) * len(cases)} responses</p>',
           '<div class="scroll"><table><thead><tr><th>Model</th><th>Functional</th>'
           '<th>Raw format</th><th>Exact</th><th>Structure</th><th>Tokens/s</th>'
           '<th>Median ms</th></tr></thead><tbody>']
    for key, label in labels.items():
        row = stats[key]
        out.append(f"<tr><th>{label}</th>")
        for name in ("functional", "format", "exact", "structural"):
            passed, total = int(row[name]["passed"]), int(row[name]["total"])
            bar = f'<meter value="{passed}" max="{total}"></meter>' if name == "functional" else ""
            out.append(f"<td>{bar}{passed}/{total}</td>")
        out.append(f'<td>{float(row["tokens_per_second"]):.2f}</td>'
                   f'<td>{int(row["median_latency_ms"])}</td></tr>')
    has_changes = any(row["gained_vs_base"] or row["lost_vs_base"] for row in stats.values())
    toggle = ('<input id="filter" type="checkbox" checked> '
              '<label for="filter">Only show tasks where some candidates passed and others did not</label>')
    out.append('</tbody></table></div><h2>Inspect responses</h2>'
               '<p>Open a task to compare raw answers. Green means all behavioral checks passed. '
               'Orange includes wrong answers and unsupported code. Gray means no behavioral checks. '
               'The number after @ is the first failed test, starting at 1.</p>'
               + (toggle if has_changes else ""))
    previous = None
    for index, case in enumerate(cases):
        if previous != case["category"]:
            if previous:
                out.append("</section>")
            previous = case["category"]
            out.append(f"<section><h2>{escape(previous.title())}</h2>")
        grades = {k: stats[k]["cases"][case["id"]] for k in labels}
        different = len({g["functional"] == "pass" for g in grades.values()}) > 1
        out.append('<details class="' + ("different" if different else "unchanged") + '">')
        out.append(f'<summary><b>{escape(case["id"])}</b>')
        for key, label in labels.items():
            outcome = grades[key]["functional"]
            color = "na" if outcome is None else "good" if outcome == "pass" else "bad"
            out.append(f'<span class="{color}">{label} · {escape(outcome or "n/a")}</span>')
        out.append(f'</summary><h3>Request</h3><pre>{escape(case["prompt"])}</pre>')
        reference = case.get("reference", case["expected"])
        if isinstance(reference, (str, dict)):
            answer = reference if isinstance(reference, str) else json.dumps(reference, indent=2)
            out.append(f'<h3>Reference source</h3><pre>{escape(answer)}</pre>')
        vectors = case.get("checks", case["expected"])
        out.append(f'<h3>Expected results</h3><pre>{escape(json.dumps(vectors, ensure_ascii=False))}</pre>')
        out.append('<div class="grid">')
        for key, label in labels.items():
            result, grade = groups[key][index], grades[key]
            flags = [field for field in ("format", "exact", "structural") if grade[field] is False]
            note = " · Missed " + ", ".join(flags) if flags else ""
            out.append(f'<article><h3>{label} · {float(result["elapsed_seconds"]):.2f} s{note}</h3>'
                       f'<pre>{escape(result["text"])}</pre></article>')
        out.append("</div></details>")
    out.append('</section><footer>Local comparison · Keep raw answers private<br>'
               f'Input SHA-256 {escape(report["input_sha256"])}</footer></body></html>')
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.input.open("rb") as src:
        html = render(src.read(MAX_REPORT + 1), decode(args.scores.read_bytes()))
    with args.output.open("x", encoding="utf-8", newline="\n") as dest:
        dest.write(html)


if __name__ == "__main__":
    main()
