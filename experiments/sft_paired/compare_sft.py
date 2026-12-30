#!/usr/bin/env python3
"""Paired pre/post-SFT analysis for flight recommendation predictions.

Uses one explicit gold-label file. Does not train models or infer missing labels.
All inputs are JSONL with keys user, n_obs, set, rec (predictions)
or user, n_obs, set, label (gold). `rec` and `label` are 0-based 0..2.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

KEYS = ("user", "n_obs", "set")


def load_jsonl(path, value_key, allow_null=False):
    records = {}
    with open(path, encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            if any(k not in item for k in KEYS):
                raise ValueError(f"{path}:{lineno}: missing case ID field")
            case = tuple(item[k] for k in KEYS)
            if case in records:
                raise ValueError(f"{path}:{lineno}: duplicate case {case}")
            if value_key not in item:
                raise ValueError(f"{path}:{lineno}: missing '{value_key}'")
            value = item[value_key]
            if value is not None and (type(value) is not int or value not in (0, 1, 2)):
                raise ValueError(f"{path}:{lineno}: {value_key} must be 0, 1, 2 or null")
            if value is None and not allow_null:
                raise ValueError(f"{path}:{lineno}: gold label cannot be null")
            records[case] = value
    if not records:
        raise ValueError(f"Empty dataset: {path}")
    return records


def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, required=True, help="JSONL with user,n_obs,set,label")
    parser.add_argument("--before", type=Path, required=True, help="JSONL baseline predictions (rec)")
    parser.add_argument("--after", type=Path, required=True, help="JSONL fine-tuned predictions (rec)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    gold = load_jsonl(args.gold, "label")
    before = load_jsonl(args.before, "rec", allow_null=True)
    after = load_jsonl(args.after, "rec", allow_null=True)
    ids = set(gold) & set(before) & set(after)
    if not ids:
        raise ValueError("No matched cases. Check user/n_obs/set IDs.")
    print(f"Coverage: {len(ids)}/{len(gold)} gold cases; "
          f"unmatched before={len(set(before) - ids)}, after={len(set(after) - ids)}")
    if len(ids) != len(gold) or len(ids) != len(before) or len(ids) != len(after):
        raise ValueError("Incomplete paired coverage: refusing misleading accuracy comparison")

    rows = []
    by_round = {}
    for key in sorted(ids):
        target, b, a = gold[key], before[key], after[key]
        b_ok, a_ok = b == target, a == target
        status = ("both_correct" if b_ok and a_ok else
                  "improved" if a_ok else "regressed" if b_ok else "both_wrong")
        rows.append(dict(zip(KEYS, key), label=target, before=b, after=a,
                         before_correct=int(b_ok), after_correct=int(a_ok), status=status))
        by_round.setdefault(key[1], []).append(rows[-1])

    summary = []
    for group, items in [("all", rows)] + [(str(r), vals) for r, vals in sorted(by_round.items())]:
        n = len(items)
        b_accuracy = sum(x["before_correct"] for x in items) / n
        a_accuracy = sum(x["after_correct"] for x in items) / n
        counts = Counter(x["status"] for x in items)
        summary.append({"n_obs": group, "cases": n,
                        "baseline_accuracy": round(b_accuracy, 6),
                        "finetuned_accuracy": round(a_accuracy, 6),
                        "delta_percentage_points": round(100 * (a_accuracy - b_accuracy), 3),
                        "improved": counts["improved"], "regressed": counts["regressed"],
                        "both_correct": counts["both_correct"], "both_wrong": counts["both_wrong"]})

    write_csv(args.out / "paired_cases.csv", rows,
              [*KEYS, "label", "before", "after", "before_correct", "after_correct", "status"])
    write_csv(args.out / "summary.csv", summary,
              ["n_obs", "cases", "baseline_accuracy", "finetuned_accuracy",
               "delta_percentage_points", "improved", "regressed", "both_correct", "both_wrong"])
    print(json.dumps(summary, indent=2))
    print("No causal claim: attribution requires identical model, data, decoding and evaluation settings.")


if __name__ == "__main__":
    main()
