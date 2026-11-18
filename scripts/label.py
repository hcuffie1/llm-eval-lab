"""Label a random sample of judge-graded answers yourself, blind to the judge.

    python scripts/label.py            # labels answers from runs/live/answers.jsonl
    python scripts/label.py --n 100

For each answer you see the question, the reference answers and the system's
answer, and type y (correct), n (incorrect), s (skip) or q (save and quit).
The judge's verdict is hidden so it can't anchor you. Progress is saved after
every label, so you can stop and come back. Labels go to labels/human_labels.csv,
which the report uses to measure and correct for judge error.
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join(ROOT, "runs", "live", "answers.jsonl"))
    ap.add_argument("--out", default=os.path.join(ROOT, "labels", "human_labels.csv"))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.run)]
    judged = [r for r in rows if r["needs_judge"]]
    order = np.random.default_rng(args.seed).permutation(len(judged))[: args.n]
    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = {(r["system"], r["qid"]) for r in csv.DictReader(f)}
    else:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", newline="") as f:
            csv.writer(f).writerow(["system", "qid", "human_correct"])

    todo = [judged[i] for i in order if (judged[i]["system"], judged[i]["qid"]) not in done]
    print(f"{len(done)} labeled so far, {len(todo)} to go. y = correct, n = incorrect, s = skip, q = quit.\n")
    for k, r in enumerate(todo, 1):
        print(f"[{k}/{len(todo)}] {r['question']}")
        print("  references: " + " | ".join(r["references"]))
        print(f"  answer:     {r['answer']}")
        while True:
            key = input("  correct? ").strip().lower()
            if key in {"y", "n", "s", "q"}:
                break
        if key == "q":
            break
        if key == "s":
            continue
        with open(args.out, "a", newline="") as f:
            csv.writer(f).writerow([r["system"], r["qid"], int(key == "y")])
        print()
    print(f"Saved to {os.path.relpath(args.out, ROOT)}. Rerun the report with: python scripts/run_eval.py --report-only")


if __name__ == "__main__":
    main()
