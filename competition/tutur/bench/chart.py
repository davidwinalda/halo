"""Write docs/results.html: the TuturBench road from the baseline to the final model, one row per system.
Usage (from competition/tutur/): python bench/chart.py --final q35-v1-e2
Every number comes from score.summarize on bench/runs/<system>; nothing is typed in by hand.
"""
import argparse
import html
import json
from pathlib import Path

import score

ROWS = [  # (system, label, role) in the order the work happened
    ("base-strong", "Baseline: Qwen3-4B + strong prompt, no training", "reference"),
    ("sft-2152", "Qwen3 · SFT, first data (v0), 2 passes", "student"),
    ("sft-v1-2364", "Qwen3 · SFT, better data (v1), 2 passes", "student"),
    ("sft-v1-2364-e3", "Qwen3 · v1, 3 passes", "student"),
    ("sft-v1-2364-e4", "Qwen3 · v1, 4 passes", "student"),
    ("sft-v1-2364-e4-bo4", "Qwen3 · v1, 4 passes, best of 4 drafts", "student"),
    ("sft-v2-2538-e4", "Qwen3 · more data (v2), 4 passes", "student"),
    ("q35-v1-e4", "Qwen3.5 · v1, 4 passes", "student"),
    ("q35-v1-e3", "Qwen3.5 · v1, 3 passes", "student"),
    ("q35-v1-e2", "Qwen3.5 · v1, 2 passes", "student"),
    ("q35-v4s7-e2", "Qwen3.5 · judge-picked Kimi keys in 4 weak genres", "student"),
    ("q35-v5-e2", "Qwen3.5 · judge-picked Kimi keys, narration + dialog only", "student"),
    ("teacher-bold", "Target: teacher GLM-5.3 (writes the training answers)", "reference"),
]
COLUMNS = [("fair", "Fair score"), ("human", "Sounds human"), ("hard_ok", "Hard facts kept"),
           ("ai_phrases", "AI phrases"), ("left_alone", "Good text left alone")]


def metrics(system: str) -> dict:
    m = score.summarize(system)
    rows = [json.loads(line) for line in (score.RUNS / system / "scores.jsonl").read_text().splitlines()]
    voted = [r for r in rows if r["part"] != "dont_touch" and "votes" in r]
    m["human"] = 0.5 if system == score.REFERENCE else sum(sum(r["votes"].values()) for r in voted) / (4 * len(voted))
    return m


def pct(v) -> str:
    return "–" if v is None else f"{100 * v:.0f}%"


def page(final: str, tag_text: str = "FINAL") -> str:
    data = [(s, label, "final" if s == final else role, metrics(s)) for s, label, role in ROWS]
    top = max(m["fair"] for *_, m in data)
    bars, table = [], []
    for s, label, role, m in data:
        width = 100 * m["fair"] / top
        tip = " · ".join(f"{name} {pct(m.get(k))}" for k, name in COLUMNS)
        tag = f' <b class="tag">{html.escape(tag_text)}</b>' if role == "final" else ""
        bars.append(f'<div class="row" title="{html.escape(tip)}"><div class="name">{html.escape(label)}{tag}</div>'
                    f'<div class="track"><div class="bar {role}" style="width:{width:.1f}%"></div>'
                    f'<span class="val">{pct(m["fair"])}</span></div></div>')
        cells = "".join(f"<td>{pct(m.get(k))}</td>" for k, _ in COLUMNS)
        table.append(f'<tr class="{role}"><td>{html.escape(label)}{tag}</td>{cells}<td><code>{s}</code></td></tr>')
    head = "".join(f"<th>{name}</th>" for _, name in COLUMNS)
    return TEMPLATE.format(bars="\n".join(bars), head=head, rows="\n".join(table))


TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>tutur. — TuturBench final results</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
.viz-root {{ color-scheme: light; --surface-1:#ffffff; --surface-2:#f4f4f4; --text-primary:#191919;
  --text-secondary:#666666; --grid:#e2e2e2; --series-1:#257de0; --final:#1557a8; --reference:#a6a6a6; }}
@media (prefers-color-scheme: dark) {{ :root:where(:not([data-theme="light"])) .viz-root {{ color-scheme: dark;
  --surface-1:#191919; --surface-2:#232323; --text-primary:#efefef; --text-secondary:#9c9c9c; --grid:#333333;
  --series-1:#338ced; --final:#7db6f5; --reference:#6b6b6b; }} }}
body {{ margin:0; }}
.viz-root {{ background:var(--surface-1); color:var(--text-primary); font:15px/1.5 system-ui, sans-serif;
  max-width:980px; margin:0 auto; padding:32px 24px 64px; }}
h1 {{ font-size:26px; margin:0 0 4px; }} h2 {{ font-size:19px; margin:36px 0 8px; }}
.sub, .note {{ color:var(--text-secondary); }} .note {{ font-size:13.5px; }}
.row {{ display:grid; grid-template-columns: 360px 1fr; gap:12px; align-items:center; padding:3px 0; }}
.name {{ font-size:14px; text-align:right; }}
.track {{ display:flex; align-items:center; gap:8px; border-left:1px solid var(--grid); min-height:22px; }}
.bar {{ height:14px; border-radius:0 4px 4px 0; }}
.bar.student {{ background:var(--series-1); }} .bar.final {{ background:var(--final); height:18px; }}
.bar.reference {{ background:var(--reference); }}
.val {{ font-size:13.5px; font-variant-numeric:tabular-nums; }}
.row:hover .name, .row:hover .val {{ font-weight:600; }}
.tag {{ font-size:11px; letter-spacing:.04em; border:1px solid var(--text-secondary); border-radius:4px;
  padding:0 4px; margin-left:4px; }}
.key {{ display:flex; gap:18px; font-size:13.5px; color:var(--text-secondary); margin:8px 0 12px; }}
.key i {{ display:inline-block; width:12px; height:12px; border-radius:3px; margin-right:6px; vertical-align:-1px; }}
table {{ border-collapse:collapse; width:100%; font-size:13.5px; font-variant-numeric:tabular-nums; }}
th, td {{ padding:6px 8px; border-bottom:1px solid var(--grid); text-align:right; }}
th:first-child, td:first-child {{ text-align:left; }} tr.final td {{ font-weight:600; background:var(--surface-2); }}
code {{ font-size:12px; color:var(--text-secondary); white-space:nowrap; }}
</style></head>
<body><main class="viz-root">
<h1>tutur. — TuturBench final results</h1>
<p class="sub">Fair score: how often the judges pick our answer as the more human one, counted only when every hard fact
(names, numbers, prices, dates, places, links, conditions) is kept. 240 rewrite items; the baseline ties itself at 50%.</p>
<div class="key"><span><i style="background:var(--series-1)"></i>our trained models</span>
<span><i style="background:var(--final)"></i>final model</span>
<span><i style="background:var(--reference)"></i>baseline and target (not trained by us)</span></div>
{bars}
<p class="note">Hover a row for all five scores. Bars are scaled to the highest score.</p>
<h2>All scores</h2>
<table><thead><tr><th>System</th>{head}<th>Run</th></tr></thead><tbody>
{rows}
</tbody></table>
<h2>How it was measured</h2>
<p class="note">Judges: DeepSeek-V4.1-Flash and Kimi-K3, each asked twice with the two answers swapped, comparing every
answer with the baseline's. Hard facts: DeepSeek-V4.1-Flash on Baseten for every row. Good text left alone: the
36 items whose draft was already natural, counted as kept when under 10% of the words changed. Same 276 items,
same prompts, sampling at temperature 0.7 for every system.</p>
</main></body></html>
"""

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", required=True)
    ap.add_argument("--tag", default="FINAL", help="label on the highlighted row, e.g. CANDIDATE before it is locked")
    args = ap.parse_args()
    out = Path(__file__).resolve().parent.parent / "docs" / "results.html"
    out.write_text(page(args.final, args.tag))
    print("wrote", out)
