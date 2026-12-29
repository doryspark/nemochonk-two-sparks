"""Recompute the R10 figures that follow from the published summaries."""
import csv
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "results" / "r10"


def rows(name):
    with open(DATA / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check():
    problems = []
    for r in rows("speed.csv"):
        if r["tokens"] and r["seconds"]:
            rate = float(r["tokens"]) / float(r["seconds"])
            if abs(rate - float(r["tok_s"])) > 0.01:
                problems.append(f"speed: {r['workload']}: {rate:.2f}")
    for r in rows("prefill.csv"):
        rate = int(r["prompt_tokens"]) / float(r["seconds"])
        if abs(rate - float(r["tok_s"])) > 0.6:
            problems.append(f"prefill: {r['prompt_tokens']}: {rate:.1f}")
    for r in rows("quality.csv"):
        pct = 100 * int(r["right"]) / int(r["total"])
        if abs(pct - float(r["pct"])) > 0.006:
            problems.append(f"quality: {r['test']}: {pct:.2f}")
    for r in rows("checks.csv"):
        if int(r["completed"]) + int(r["cancelled_on_purpose"]) + int(r["errors"]) != int(r["requests"]):
            problems.append(f"checks: {r['build']}: the counts do not add up")
    return problems


def main():
    for name in ("agreement.csv", "speed.csv", "prefill.csv", "quality.csv", "checks.csv"):
        table = rows(name)
        print(f"\n{name}")
        for r in table:
            print("  " + " | ".join(v for v in r.values() if v))
    problems = check()
    print("\n" + ("\n".join(problems) if problems else "All derived figures match."))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
