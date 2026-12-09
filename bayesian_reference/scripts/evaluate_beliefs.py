"""Evaluate stated beliefs and actions of a predictions file with the regret decomposition (Sun et al.) under p*.

    python scripts/evaluate_beliefs.py PREDICTIONS.jsonl [--users 0-49|all] [--n-obs 1,5|all] [--sets 0-99|all]
        [--failed-policy exclude|chance] [--out-json outputs/x.json] [--name MODEL] [--interaction F] [--heldout F]

p* is the exact Bayesian posterior predictive of the user's choice (bayes_ref/flight_beliefs.py); the loss is
zero-one over the K options. The subset the file covers must be declared with --users / --n-obs / --sets
(default: all, i.e. the full 374,400-record file). Exit code 1 on any validation error, with the message printed.

Regrets measure deviation from Bayesian-optimal decisions under p*; they are not accuracy. The "+-" values are the
SE: standard error of the mean over users (not comparable to the paper's error bars, see README).
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bayes_ref import config  # noqa: E402
from bayes_ref.data_io import load_eval_interactions, load_heldout  # noqa: E402
from bayes_ref.flight_beliefs import evaluate_belief_file  # noqa: E402
from evaluate_file import fmt, parse_ids, to_jsonable  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

_METRICS = (
    ("R_total", "r_total_norm"),
    ("R_belief", "r_belief_norm"),
    ("R_opt", "r_opt_norm"),
    ("accuracy", "accuracy"),
    ("belief_mse", "belief_mse"),
    ("KL", "kl_divergence"),
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predictions", type=Path)
    ap.add_argument("--users", default="all")
    ap.add_argument("--n-obs", default="all")
    ap.add_argument("--sets", default="all")
    ap.add_argument("--failed-policy", choices=config.FAILED_RECORD_REGRET_POLICIES,
                    default=config.FAILED_RECORD_REGRET_POLICY)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--name", default=None, help="model name for the table and JSON (default: file stem)")
    ap.add_argument("--interaction", type=Path, default=ROOT / config.EVAL_INTERACTION_PATH)
    ap.add_argument("--heldout", type=Path, default=ROOT / config.EVAL_HELDOUT_PATH)
    args = ap.parse_args(argv)
    name = args.name or args.predictions.stem

    try:
        users = parse_ids(args.users, "users")
        n_obs = parse_ids(args.n_obs, "n-obs")
        sets = parse_ids(args.sets, "sets")
        interaction = load_eval_interactions(args.interaction)
        heldout = load_heldout(args.heldout)
        ev = evaluate_belief_file(args.predictions, interaction, heldout, users=users, n_obs=n_obs, sets=sets,
                                  policy=args.failed_policy)
    except (ValueError, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    obs = ev["n_obs"]
    counts = ev["counts"]
    print(f"file: {args.predictions}  (model: {name})")
    print(f"subset: {ev['n_users']} users ({args.users}), n_obs {obs}, {ev['n_sets']} sets ({args.sets}); "
          f"{ev['n_lines']} records; failed policy: {ev['policy']}")
    print("Regrets (normalized, zero-one loss over the options) measure deviation from Bayesian-optimal decisions")
    print("under p*, not accuracy. R_total = R_belief + R_opt. accuracy = rec == stored label (rec null counts 0).")
    print("mean +- se over users (per-user mean over included cases first)\n")
    head = (f"{'n_obs':>5} | " + " | ".join(f"{label:>15}" for label, _ in _METRICS)
            + f" | {'n_failed':>8} | {'n_excluded':>10} | {'n_renorm':>8}")
    print(head)
    print("-" * len(head))
    for i, n in enumerate(obs):
        cells = [fmt(ev[key]["mean"][i], ev[key]["se"][i]) for _, key in _METRICS]
        print(f"{n:>5} | " + " | ".join(f"{c:>15}" for c in cells)
              + f" | {counts['n_failed'][i]:>8} | {counts['n_excluded'][i]:>10} | {counts['n_renormalized'][i]:>8}")
    t = ev["totals"]
    print(f"\ntotals: {t['n_cases']} cases, {t['n_failed']} failed ({t['n_rec_null']} rec null, "
          f"{t['n_belief_null']} belief null or missing, {t['n_belief_invalid']} belief invalid), "
          f"{t['n_excluded']} excluded, {t['n_renormalized']} renormalized, {t['n_truncated']} truncated")

    if args.out_json:
        out = {"name": name, "predictions": str(args.predictions), "users": args.users, "sets": args.sets,
               **{key: val for key, val in ev.items() if key != "per_case"}}
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8", newline="\n") as f:
            json.dump(to_jsonable(out), f, indent=1)
            f.write("\n")
        print(f"wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
