"""Read Tutur Studio's event log from the tutur-halo volume (studio_logs/<UTC date>.jsonl).

  python studio/logs.py                      # today (UTC), one block per visitor try
  python studio/logs.py --date 2026-12-13 --last 5
  python studio/logs.py --events             # every event line, system ones included
  python studio/logs.py --raw > day.jsonl    # the file as is
"""
import argparse
import json
import subprocess
import sys
from collections import OrderedDict
from datetime import datetime, timedelta, timezone

WIB = timezone(timedelta(hours=7))


def fetch(date: str) -> list[dict]:
    """The day's gate and GPU files (and the single file of the first logging version), merged by time."""
    rows = []
    for name in (f"{date}-gate.jsonl", f"{date}-gpu.jsonl", f"{date}.jsonl"):
        out = subprocess.run([sys.executable, "-m", "modal", "volume", "get", "tutur-halo", f"studio_logs/{name}", "-"],
                             capture_output=True, text=True)
        if out.returncode == 0:  # modal adds a status line after the file
            rows += [json.loads(line) for line in out.stdout.splitlines() if line.startswith("{")]
    if not rows:
        sys.exit(f"no log for {date}")
    return sorted(rows, key=lambda r: r["ts"])


def wib(ts: str) -> str:
    return datetime.fromisoformat(ts).astimezone(WIB).strftime("%H:%M:%S")


def show_events(rows: list[dict]) -> None:
    skip = {"ts", "event", "container", "source", "prompt", "answer", "traceback", "text"}
    for r in rows:
        rest = " ".join(f"{k}={v}" for k, v in r.items() if k not in skip and v is not None)
        print(f"{wib(r['ts'])}  {r['event']:<16} {rest}")
        if r.get("traceback"):
            print("    " + r["traceback"].rstrip().replace("\n", "\n    "))


def show_tries(rows: list[dict], last: int) -> None:
    tries: OrderedDict[str, list[dict]] = OrderedDict()
    for r in rows:
        if r.get("rid") and r["rid"] != "warmup":
            tries.setdefault(r["rid"], []).append(r)
    work = [(rid, ev) for rid, ev in tries.items() if any(e["event"] in ("generation", "blocked", "rejected",
                                                                         "limited", "error") for e in ev)]
    for rid, ev in work[-last:] if last else work:
        req = next((e for e in ev if e["event"] == "request"), {})
        print(f"\n=== {wib(ev[0]['ts'])} WIB  {req.get('path', '?')}  status {req.get('status', '?')}  "
              f"user {req.get('user') or req.get('visitor', '?')}  [{rid}]")
        for e in ev:
            if e["event"] == "generation":
                print(f"--- {e['mode']} / {e['model']}: {e['output_tokens']} tokens, first word "
                      f"{e['first_token_seconds']} s, done {e['seconds']} s, {e['tokens_per_second']} tok/s, "
                      f"{e['finished']}{', HIT TOKEN LIMIT' if e['hit_token_limit'] else ''}")
                print("[input]\n" + e["prompt"].strip() + "\n[output]\n" + e["answer"].strip())
            elif e["event"] == "guard":
                verdict = e.get("error") or f"safety={e.get('safety')} style={e.get('style')}"
                print(f"--- White Circle on {e['target']} ({e['seconds']} s): {verdict}")
            elif e["event"] in ("blocked", "rejected", "limited", "refunded", "error"):
                print(f"--- {e['event'].upper()}: " + json.dumps({k: v for k, v in e.items()
                                                                  if k not in ("ts", "container", "rid")},
                                                                 ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", default=datetime.now(timezone.utc).strftime("%Y-%m-%d"), help="UTC date of the file")
    ap.add_argument("--last", type=int, default=0, help="only the newest N tries")
    ap.add_argument("--events", action="store_true", help="every event line, one per row")
    ap.add_argument("--raw", action="store_true", help="print the JSON lines as stored")
    args = ap.parse_args()
    rows = fetch(args.date)
    if args.raw:
        print("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    elif args.events:
        show_events(rows)
    else:
        show_tries(rows, args.last)


if __name__ == "__main__":
    main()
