"""Does a lower sampling temperature cut TuturLM's odd words? 100 held-out stress requests (10 per content type) at
temperature 0.7 (the stress run), 0.5 and 0.3, each audited by DeepSeek with v6's audit prompt (the one checked against
David's 20 marks). Cached in work/temp_audit.jsonl; prints the share of answers with each fault and the median length.

  python experiments/stress/temp_test.py     (after bench/runs/stress-hold-t05 and -t03 outputs are fetched)
"""
import json
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "data"))
import v6  # noqa: E402

b, st = v6.b, v6.st
RUNS = {"t0.7": "stress-edit", "t0.5": "stress-hold-t05", "t0.3": "stress-hold-t03"}
AUDITOR = v6.AUDITORS[0]


def main() -> None:
    v6.a.load_env()
    ids = [json.loads(line)["id"] for line in (st.RUNS / "stress-hold" / "prompts.jsonl").read_text().splitlines()]
    briefs = {x["id"]: x for x in st.load_briefs()}
    drafts = st.all_drafts()
    answers = {t: {r["id"]: r["answer"] for r in st.read_jsonl(st.RUNS / run / "outputs.jsonl")} for t, run in RUNS.items()}
    store = b.Store("temp_audit", HERE / "work")
    jobs = [{"key": f"{t}|{i}", "t": t, "id": i} for t in RUNS for i in ids if i in answers[t]]

    def one(job):
        out = v6.audit_text(AUDITOR, briefs[job["id"]]["brief"], drafts[job["id"]][0], answers[job["t"]][job["id"]])
        return None if out is None else {"t": job["t"], "id": job["id"], "audit": out}

    store.run(jobs, one, "temperature audit")
    print(f"{'temp':5} {'n':>4} {'any':>5} " + " ".join(f"{k:>9}" for k in v6.ISSUES) + "  words")
    for t in RUNS:
        rows = [r for r in store.rows.values() if r["t"] == t]
        n = len(rows)
        if not n:
            continue
        words = median(len(answers[t][r["id"]].split()) for r in rows)
        print(f"{t:5} {n:4} {sum(bool(v6.faults(r['audit'])) for r in rows) / n:5.0%} "
              + " ".join(f"{sum(bool(r['audit'][k]) for r in rows) / n:9.0%}" for k in v6.ISSUES) + f"  {words:.0f}")


if __name__ == "__main__":
    main()
