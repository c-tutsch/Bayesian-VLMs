"""Compare the sampled Thinking pilot with saved predictions on the same cases."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from run_flight_ada import DATA, QWEN_THINKING_SAMPLING, PaperDataset, read_case_file, read_users
from summarize_flight_ada import load_shards, predictions, write_csv

MATCHING_SETTINGS = ("model", "revision", "dtype", "vllm", "sampling", "reference_commit", "dataset_sha256")


def score_cases(directory, shards, mode, expected_cases, labels):
    seen = set()
    correct = Counter()
    invalid = Counter()
    for row in predictions(directory, mode, shards):
        key = (row["user"], row["n_obs"], row["set"])
        if key not in expected_cases:
            continue
        user, observation, offer = key
        seen.add(key)
        correct[observation] += row["rec"] == labels[user][offer]
        invalid[observation] += row["rec"] is None
    if seen != expected_cases:
        raise ValueError(f"Missing selected cases in {directory} ({mode}).")
    return correct, invalid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("--case-file", "--pilot", "--without-thinking", "--thinking-1024", "--out"):
        parser.add_argument(option, required=True, type=Path)
    args = parser.parse_args()

    dataset = PaperDataset(DATA)
    users, offers, observations, formats = read_case_file(args.case_file, dataset)
    pilot_shards, settings, _ = load_shards(args.pilot, False, users)
    if (settings["sets"], settings["n_obs"], settings["formats"]) != (offers, observations, formats):
        raise ValueError("The pilot predictions use a different case selection.")
    if not settings["thinking"] or settings["think_budget"] != 8192 or (
        settings["thinking_sampling"] != QWEN_THINKING_SAMPLING
    ):
        raise ValueError("Expected the 8,192-token sampled Thinking pilot.")
    for path, digest in settings["dataset_sha256"].items():
        if sha256((DATA / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Evaluation data changed: {path}")

    no_shards, no_settings, _ = load_shards(args.without_thinking, False)
    old_users = read_users(Path(__file__).with_name("users-160.json"), len(dataset.users))
    low_shards, low_settings, _ = load_shards(args.thinking_1024, False, old_users)
    if no_settings["thinking"] or not low_settings["thinking"] or low_settings["think_budget"] != 1024:
        raise ValueError("Expected the saved direct-answer and 1,024-token runs.")
    for reference in (no_settings, low_settings):
        if any(reference[key] != settings[key] for key in MATCHING_SETTINGS):
            raise ValueError("A reference uses a different model, revision or evaluation protocol.")
        for mode, digest in settings["manifests_sha256"].items():
            if reference["manifests_sha256"].get(mode) != digest:
                raise ValueError(f"A reference uses different image cards for {mode}.")

    labels = [row["idxs"] for row in dataset.heldout["user_idxs"]]
    expected_cases = set(product(users, observations, offers))
    cases_per_round = len(users) * len(offers)
    report = []
    for mode in formats:
        no, no_invalid = score_cases(args.without_thinking, no_shards, mode, expected_cases, labels)
        low, low_invalid = score_cases(args.thinking_1024, low_shards, mode, expected_cases, labels)
        pilot, pilot_invalid = score_cases(args.pilot, pilot_shards, mode, expected_cases, labels)
        for n in observations:
            report.append(dict(
                format=mode, n_obs=n, cases=cases_per_round,
                without_thinking_accuracy=no[n] / cases_per_round,
                thinking_1024_accuracy=low[n] / cases_per_round,
                thinking_8192_accuracy=pilot[n] / cases_per_round,
                change_vs_1024_pp=100 * (pilot[n] - low[n]) / cases_per_round,
                without_thinking_invalid=no_invalid[n], thinking_1024_invalid=low_invalid[n],
                thinking_8192_invalid=pilot_invalid[n],
            ))
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "paired-comparison.csv", report)
    summary = dict(users=users, sets=offers, n_obs=observations, settings=settings, comparison=report)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Compared {len(expected_cases) * len(formats):,} matched cases per run.")


if __name__ == "__main__":
    main()
