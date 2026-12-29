import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from compare_thinking_pilot import MATCHING_SETTINGS
from run_flight_ada import DATA, PaperDataset, QWEN_THINKING_SAMPLING, read_users
from summarize_flight_ada import load_shards, predictions, write_csv

SAME_RUN = (*MATCHING_SETTINGS, "runner_sha256", "thinking_code_sha256", "thinking",
            "think_budget", "thinking_sampling", "context", "batch_size")
MODES = ("text", "ocr", "diagrams", "diagrams-noise")


def selected_predictions(path, mode, shards, wanted):
    result = {}
    for row in predictions(path, mode, shards):
        key = (row["user"], row["n_obs"], row["set"])
        if key in wanted:
            if key in result:
                raise ValueError(f"Duplicate case {key} in {path} ({mode}).")
            result[key] = row["rec"]
    if set(result) != wanted:
        raise ValueError(f"Missing {len(wanted - set(result))} cases in {path} ({mode}).")
    return result


def high_predictions(mode, args, study, sample_settings, card_signatures):
    configurations = (
        ((args.original_text if mode == "text" else args.original_images / mode),
         study["pilot_users"], [0, 5]),
        (args.run / "pilot-middle" / mode, study["pilot_users"], [1, 2, 3, 4]),
        (args.run / "extra" / mode, study["additional_users"], study["n_obs"]),
    )
    merged = {}
    for path, users, observations in configurations:
        shards, settings, _ = load_shards(path, False, users)
        assert settings["formats"] == [mode] and settings["n_obs"] == observations
        assert settings["sets"] == study["sets"] and all(settings[k] == sample_settings[k] for k in SAME_RUN)
        if mode != "text":
            assert settings["manifests_sha256"].get(mode) == card_signatures[mode]
        wanted = set(product(users, observations, study["sets"]))
        assert not (wanted & set(merged))
        merged.update(selected_predictions(path, mode, shards, wanted))
    return merged


def as_array(cases, study):
    return np.array([[[cases[u, n, s] if cases[u, n, s] is not None else -1 for s in study["sets"]]
                       for n in study["n_obs"]] for u in study["users"]], dtype=np.int8)


def bounds(delta, users, offers):
    draws = ((users @ delta.astype(np.float32)) * offers).sum(axis=1) / delta.size
    return 100 * np.quantile(draws, [.025, .975])


def main():
    parser = argparse.ArgumentParser()
    for arg in ("study", "original-text", "original-images", "run", "without-thinking", "thinking-1024", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    study = json.loads(args.study.read_text())
    dataset = PaperDataset(DATA)
    users, offers, rounds = (study[k] for k in ("users", "sets", "n_obs"))
    assert len(users) == len(set(users)) == 40 and len(offers) == len(set(offers)) == 58
    assert rounds == list(range(6)) and tuple(study["formats"]) == MODES
    assert set(study["pilot_users"]).isdisjoint(study["additional_users"])
    assert sorted(study["pilot_users"] + study["additional_users"]) == users
    wanted = set(product(users, rounds, offers))

    _, sample_settings, _ = load_shards(args.original_text, False, study["pilot_users"])
    assert sample_settings["thinking"] and sample_settings["think_budget"] == 8192
    assert sample_settings["thinking_sampling"] == QWEN_THINKING_SAMPLING
    for path, digest in sample_settings["dataset_sha256"].items():
        assert sha256((DATA / path).read_bytes()).hexdigest() == digest
    old_users = read_users(Path("benchmarks/visual/users-160.json"), len(dataset.users))
    direct, direct_settings, _ = load_shards(args.without_thinking, False)
    short, short_settings, _ = load_shards(args.thinking_1024, False, old_users)
    assert not direct_settings["thinking"]
    assert short_settings["thinking"] and short_settings["think_budget"] == 1024
    for baseline in (direct_settings, short_settings):
        assert all(baseline[k] == sample_settings[k] for k in MATCHING_SETTINGS)
    card_signatures = direct_settings["manifests_sha256"]
    assert short_settings["manifests_sha256"] == card_signatures

    labels_by_user = dataset.heldout["user_idxs"]
    labels = np.array([[labels_by_user[u]["idxs"][s] for s in offers] for u in users], dtype=np.int8)[:, None, :]
    rng = np.random.default_rng(43)
    user_weights = rng.multinomial(len(users), [1 / len(users)] * len(users), size=10000).astype(np.float32)
    offer_weights = rng.multinomial(len(offers), [1 / len(offers)] * len(offers), size=10000).astype(np.float32)

    rows = []
    high_text = None
    sample_count = len(users) * len(offers)
    for mode in MODES:
        forecasts = {
            "without_thinking": as_array(selected_predictions(args.without_thinking, mode, direct, wanted), study),
            "thinking_1024": as_array(selected_predictions(args.thinking_1024, mode, short, wanted), study),
            "thinking_8192": as_array(high_predictions(mode, args, study, sample_settings, card_signatures), study),
        }
        hits = {key: (value == labels).astype(np.int8) for key, value in forecasts.items()}
        high = hits["thinking_8192"]
        if mode == "text":
            high_text = high
        for n in rounds:
            match = dict(format=mode, n_obs=n, cases=sample_count)
            for key, value in hits.items():
                match[f"{key}_correct"] = int(value[:, n].sum())
                match[f"{key}_accuracy"] = float(value[:, n].mean())
                match[f"{key}_invalid"] = int((forecasts[key][:, n] == -1).sum())
            for prefix, target in (("thinking_8192_vs_text", high_text),
                                   ("thinking_8192_vs_without_thinking", hits["without_thinking"])):
                delta = high[:, n] - target[:, n]
                lo, hi = bounds(delta, user_weights, offer_weights)
                match[f"{prefix}_pp"] = 100 * float(delta.mean())
                match[f"{prefix}_bootstrap_low_pp"] = float(lo)
                match[f"{prefix}_bootstrap_high_pp"] = float(hi)
            rows.append(match)

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "paired-comparison.csv", rows)
    summary = {
        "study": study, "thinking_settings": sample_settings, "card_manifests_sha256": card_signatures,
        "bootstrap": {"draws": 10000, "seed": 43, "axes": ["users", "held-out offers"], "percentiles": [2.5, 97.5]},
        "sources": {
            "paper": "https://www.nature.com/articles/s41467-025-67998-6",
            "data": "https://zenodo.org/records/17677329",
            "jens_text_reference": "https://github.com/c-tutsch/Bayesian-VLMs/blob/2271868c148ee176f805d0ba4543cf3575283c37/benchmarks/text/results/flight_qwen3.5-9b-think.stats.json",
        },
        "comparison": rows,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Validated {len(wanted) * len(MODES):,} matched predictions per configuration across all four formats.")


if __name__ == "__main__":
    main()
