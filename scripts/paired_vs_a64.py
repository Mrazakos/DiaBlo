"""Paired comparison of commonsense runs with a baseline run, question by question (REPORT.md section 3.2 method).

    python scripts/paired_vs_a64.py report/eval/Xperm report/eval/Xrand
    python scripts/paired_vs_a64.py ~/diablo/eval-Llama3.2-3B/A64s1 --base report/eval/A64

Each argument is an eval folder with one <task>.jsonl per task (the files evaluate_commonsense.py writes).
Prints the macro average, the difference to the baseline with a 95% paired bootstrap CI (questions resampled within
each task, 1000 resamples, seed 0) and a pooled McNemar z (positive = the baseline is better).
"""

import argparse
import json
import os

import numpy as np

TASKS = ["boolq", "piqa", "social_i_qa", "hellaswag", "winogrande", "ARC-Easy", "ARC-Challenge", "openbookqa"]


def load(folder):
    out = {}
    for t in TASKS:
        with open(os.path.join(folder, t + ".jsonl")) as f:
            rows = sorted((json.loads(line) for line in f if line.strip()), key=lambda r: r["idx"])
        out[t] = np.array([r["correct"] for r in rows], bool)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="eval folders to compare with the baseline")
    ap.add_argument("--base", default="report/eval/A64", help="baseline eval folder (default: A64)")
    ap.add_argument("--resamples", type=int, default=1000)
    args = ap.parse_args()

    base = load(args.base)
    print(f"{'run':<12} {'avg':>6} {'diff':>6}  {'95% CI':<16} McNemar z (base-only / run-only right)  per task")
    print(f"{os.path.basename(os.path.normpath(args.base)):<12} {np.mean([base[t].mean() for t in TASKS]) * 100:6.2f}")
    for folder in args.runs:
        run = load(folder)
        for t in TASKS:
            if len(run[t]) != len(base[t]):
                raise SystemExit(f"{folder}/{t}: {len(run[t])} answers, baseline has {len(base[t])}")
        rng = np.random.default_rng(0)
        boots = np.zeros(args.resamples)
        for t in TASKS:
            n = len(base[t])
            idx = rng.integers(0, n, (args.resamples, n))
            boots += run[t][idx].mean(1) - base[t][idx].mean(1)
        boots = boots / len(TASKS) * 100
        diff = np.mean([run[t].mean() - base[t].mean() for t in TASKS]) * 100
        b = sum(int((base[t] & ~run[t]).sum()) for t in TASKS)
        c = sum(int((~base[t] & run[t]).sum()) for t in TASKS)
        z = (b - c) / np.sqrt(b + c) if b + c else 0.0
        lo, hi = np.percentile(boots, [2.5, 97.5])
        per = " ".join(f"{run[t].mean() * 100:.2f}" for t in TASKS)
        name = os.path.basename(os.path.normpath(folder))
        avg = np.mean([run[t].mean() for t in TASKS]) * 100
        print(f"{name:<12} {avg:6.2f} {diff:+6.2f}  {lo:+.2f} to {hi:+.2f}   {z:5.2f} ({b} / {c})"
              f"{'':<18}{per}")


if __name__ == "__main__":
    main()
