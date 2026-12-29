# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "matplotlib"]
# ///
"""Accuracy vs. n_obs for every run in runs/ (status complete or partial), with error bars for runs on a user/set subset.

Full runs (624 users x 100 sets) have no sampling error. For subset runs, the error bar is the 95% range of
(subset accuracy - full accuracy) over random subsets of the same size, drawn from the full non-thinking runs
(widest of all full runs, seeded). Subset runs also get their non-thinking counterpart scored on the same subset.

  uv run plot_results.py   # or: python plot_results.py (needs matplotlib); writes figures/results.png
"""

import gzip
import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPS = 2000
SEED = 0

held = json.load(open("data/eval/heldout/flight.json"))
labels = np.array([u["idxs"] for u in held["user_idxs"]])
U, S = labels.shape


def open_predictions(run_dir):
    """predictions.jsonl if present (server), else the committed predictions.jsonl.gz."""
    p = Path(run_dir) / "predictions.jsonl"
    return open(p) if p.exists() else gzip.open(f"{p}.gz", "rt")


def correct_matrix(path):
    """(6, U, S) 0/1 correctness of a full run's predictions."""
    c = np.zeros((6, U, S), dtype=np.uint8)
    for line in open_predictions(path):
        d = json.loads(line)
        c[d["n_obs"], d["user"], d["set"]] = d["rec"] == labels[d["user"], d["set"]]
    return c


runs = []
for p in sorted(Path("runs").glob("*/manifest.json")):
    m = json.load(open(p))
    if m["status"] not in ("complete", "partial") or m.get("dry_run"):
        continue
    s = json.load(open(p.parent / "stats.json"))
    # runs from before --format / --prompt existed are text runs with the paper prompt
    variant = ", ".join(v for v, default in ((s.get("format"), "text"), (s.get("prompt"), "paper")) if v and v != default)
    s["name"] = s["model"].split("/")[-1] + (" thinking" if s["thinking"] else "") + (f" [{variant}]" if variant else "")
    s["path"] = p.parent
    runs.append(s)
# the runner always stores the user and set ids, so a subset is one with fewer than all of them
sub_runs = [r for r in runs if len(r.get("users", range(U))) < U or len(r.get("sets", range(S))) < S]
full_runs = [r for r in runs if r not in sub_runs]
full_c = {r["name"]: correct_matrix(r["path"]) for r in full_runs}


def error_bar(n_users, n_sets, ks):
    """95% half-width per n_obs of |subset acc - full acc|, widest over the full runs."""
    rng = np.random.default_rng(SEED)
    errs = np.zeros((REPS, len(full_c), len(ks)))
    stack = np.stack([c[ks] for c in full_c.values()])  # (M, K, U, S)
    full = stack.mean((2, 3))
    for r in range(REPS):
        us = rng.choice(U, n_users, replace=False)
        ss = rng.choice(S, n_sets, replace=False)
        errs[r] = np.abs(stack[:, :, us][:, :, :, ss].mean((2, 3)) - full)
    return np.percentile(errs, 95, axis=0).max(0)


fig, (ax, cap) = plt.subplots(2, 1, figsize=(9, 8), gridspec_kw={"height_ratios": [3, 1]})
x = np.arange(6)
colors = dict(zip([r["name"] for r in full_runs], plt.cm.tab10.colors))
for r in full_runs:
    ax.plot(x, [r["eval"][str(k)]["accuracy"] for k in x], "o-", color=colors[r["name"]],
            label=f"{r['name']} (full)")

captions = []
for r in sub_runs:
    ks = sorted(int(k) for k in r["eval"])
    acc = [r["eval"][str(k)]["accuracy"] for k in ks]
    err = error_bar(len(r["users"]), len(r["sets"]), ks)
    ax.errorbar(ks, acc, yerr=err, fmt="D--", color="tab:red", capsize=5, lw=1.5, ms=7,
                label=f"{r['name']} ({len(r['users'])}×{len(r['sets'])} subset, 95% CI)")
    for k, a, e in zip(ks, acc, err):
        cut = r["eval"][str(k)]["think_truncated"]
        ax.annotate(f"{a:.3f} ± {e:.3f}\n{cut:.1%} cut off", (k, a), textcoords="offset points",
                    xytext=(12, 0), ha="left", va="center", fontsize=8, color="tab:red")
    # Non-thinking counterpart on exactly the same users and sets (paired comparison).
    base = r["name"].removesuffix(" thinking")
    if base in full_c:
        c = full_c[base][ks][:, r["users"]][:, :, r["sets"]].mean((1, 2))
        ax.plot(ks, c, "o", mfc="none", ms=10, mew=1.5, color=colors[base], label=f"{base} (same subset)")
        captions.append(
            f"Hollow circles: non-thinking {base} scored on exactly the same subset "
            f"({', '.join(f'{v:.3f}' for v in c)} at n_obs {', '.join(map(str, ks))}). This subset is slightly "
            f"harder than average, so comparing the thinking result with these points is fairer and more "
            f"precise than comparing with the full curves."
        )
    budget = r.get("think_budget")
    captions.insert(0,
        f"Red diamonds: {r['name']} ({budget}-token thinking budget, sampled with the Qwen3.5 model-card "
        f"settings, seed {r['seed']}). A full thinking run would take about a week on one GPU, so it was run on a "
        f"seeded random subset of {len(r['users'])} of 624 users × {len(r['sets'])} of 100 option sets and scored "
        f"only at n_obs = {', '.join(map(str, ks))}; the dashed line just connects the measured points. Error bars "
        f"(95%): how far a random subset of this size lands from the full benchmark, estimated from {REPS} random "
        f"subsets of the full non-thinking runs (widest of the three models). \"Cut off\": share of thoughts that "
        f"hit the budget and were forced to answer; it grows with conversation length "
        f"({r['eval'][str(ks[-1])]['think_truncated']:.0%} at n_obs = {ks[-1]}), so the n_obs = {ks[-1]} value may differ from what unconstrained thinking would reach."
    )

ax.axhline(1 / 3, ls=":", color="gray", lw=1)
ax.text(3.5, 1 / 3 + 0.003, "chance", va="bottom", fontsize=8, color="gray")
ax.set_xlabel("n_obs (interaction rounds with feedback)")
ax.set_ylabel("accuracy on held-out option sets")
ax.set_title("Flight recommendation (Qiu et al. 2026, Fig. 2 setup)")
ax.set_xticks(x)
ax.set_xlim(-0.3, 5.9)
ax.set_ylim(0.22, None)
ax.grid(alpha=0.3)
ax.legend(fontsize=8, loc="lower right")

caption = (
    "Accuracy of choosing the user's preferred flight after the model has seen n_obs rounds of feedback. "
    "Solid lines: non-thinking runs over the full benchmark (624 simulated users × 100 held-out option sets, "
    "greedy decoding); they cover every user and set, so they have no sampling error. "
    + " ".join(captions) + " Dotted line: chance (1/3)."
)
cap.axis("off")
cap.text(0, 1, "\n".join(textwrap.wrap(caption, 130)), fontsize=8, va="top", ha="left", transform=cap.transAxes)
fig.tight_layout()
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/results.png", dpi=150)
print("wrote figures/results.png")
