#!/usr/bin/env python3
"""
Extract a compact summary from the raw coreset JSONL results.

Reads results_coreset_main/coreset_cifar10.jsonl and saves:
  scripts_plotting/paper_ready/summaries/coreset_cifar10.json

The summary stores mean test-accuracy and SE (over seeds) for every
(method, class_balanced, subset_size) combination, plus the baseline
accuracy, so the paper-ready plot can be recreated without the raw data.
"""

import json
import numpy as np
from collections import defaultdict
from pathlib import Path

project_root = Path(__file__).parent.parent.parent

DATASET = "cifar10"
INPUT_FILE = project_root / "results_coreset_main" / f"coreset_{DATASET}.jsonl"

OUTPUT_DIR = Path(__file__).parent.parent / "paper_ready" / "summaries"
OUTPUT_FILE = OUTPUT_DIR / f"coreset_{DATASET}.json"

METHOD_DISPLAY_NAMES = {
    "random":          "Random",
    "trak":            "TRAK",
    "kroninfluence":   "Kron-Influence",
    "tracin":          "GradDot",
    "repsim":          "RepSim",
    "infogain":        "InfoGain",
    "infogain_approx": "InfoGain (approx)",
    "infoloss":        "InfoLoss",
}

METHODS = list(METHOD_DISPLAY_NAMES.keys())


def load_records(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def is_class_balanced(record):
    """Normalise the heterogeneous class_balanced field to a bool."""
    val = record.get("class_balanced", None)
    if val is True:
        return True
    return False


def aggregate(records):
    """
    Group test accuracies by (method, class_balanced, subset_size, seed).

    Returns
    -------
    acc : dict[(method, cb)] -> {subset_size: [accuracy_per_seed]}
    baseline_accs : list[float]
    sizes : sorted list of subset sizes
    seeds : sorted list of seeds
    """
    acc = defaultdict(lambda: defaultdict(list))
    baseline_accs = []
    all_sizes = set()
    all_seeds = set()

    for rec in records:
        method = rec["tda_method"]
        if method not in METHODS:
            continue
        cb = is_class_balanced(rec)
        seed = rec["seed"]
        all_seeds.add(seed)
        baseline_accs.append(rec["baseline_test_accuracy"])
        for r in rec["results"]:
            s = r["subset_size"]
            acc[(method, cb)][s].append(r["test_accuracy"])
            all_sizes.add(s)

    return acc, baseline_accs, sorted(all_sizes), sorted(all_seeds)


def mean_se(values):
    n = len(values)
    m = float(np.mean(values))
    s = float(np.std(values, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return m, s


def build_summary(acc, baseline_accs, sizes, seeds):
    base_mean, base_se = mean_se(baseline_accs)

    results = {}
    for (method, cb), size_dict in acc.items():
        key = f"{method}_class_balanced" if cb else method
        accuracies = {}
        standard_errors = {}
        for s in sizes:
            vals = size_dict.get(s, [])
            if vals:
                m, se = mean_se(vals)
            else:
                m, se = None, None
            accuracies[s] = m
            standard_errors[s] = se
        results[key] = {
            "accuracies": accuracies,
            "standard_errors": standard_errors,
        }

    summary = {
        "metadata": {
            "dataset": "CIFAR-10",
            "dataset_key": DATASET,
            "experiment_type": "coreset_selection",
            "num_seeds": len(seeds),
            "seeds_used": seeds,
            "subset_sizes": sizes,
            "methods": sorted(results.keys()),
            "method_display_names": METHOD_DISPLAY_NAMES,
            "baseline_test_accuracy_mean": base_mean,
            "baseline_test_accuracy_se": base_se,
        },
        "results": results,
    }
    return summary


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    print(f"Loading {INPUT_FILE} …")
    records = load_records(INPUT_FILE)
    print(f"  {len(records)} records")

    acc, baseline_accs, sizes, seeds = aggregate(records)
    print(f"  Subset sizes : {sizes}")
    print(f"  Seeds        : {seeds}")
    base_mean, base_se = mean_se(baseline_accs)
    print(f"  Baseline acc : {base_mean:.4f} ± {base_se:.4f}")

    print("\n  Method keys in summary:")
    for key in sorted(acc.keys()):
        method, cb = key
        label = f"{method}_class_balanced" if cb else method
        n_entries = sum(len(v) for v in acc[key].values())
        print(f"    {label:30s}  ({n_entries} data points)")

    summary = build_summary(acc, baseline_accs, sizes, seeds)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved → {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
