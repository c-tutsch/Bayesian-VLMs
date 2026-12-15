# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "matplotlib"]
# ///
"""How representative is a subsampled flight run? Monte Carlo over the existing full non-thinking runs.

Design: random users x random option sets, 3 users per set (users vary ~3x more than sets), the same subset
for every model and n_obs. Each subsample is compared against the full 624 x 100 result.

  uv run plot_sampling.py   # from benchmarks/text, writes figures/sampling.png
"""

import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RUNS = {  # full non-thinking runs used as ground truth
    "qwen2.5-7b": "runs/2026-11-12_qwen2.5-7b",
    "qwen2.5-32b": "runs/2026-11-15_qwen2.5-32b",
    "qwen3.5-9b": "runs/2026-11-16_qwen3.5-9b",
}
MODELS = list(RUNS)
RATIO = 3  # users per set
SETS = [5, 10, 15, 20, 25, 35, 40, 50, 58, 70, 85, 100]  # n_sets per subsample; n_users = RATIO * n_sets
BANDS = [10, 40, 58]  # subsample sizes shown as accuracy bands (right panel)
BAND_MODEL = "qwen3.5-9b"
REPS = 2000
SEED = 0
SEC_PER_PROMPT = 2.14  # thinking, 4096-token budget, one L40S (from the Qwen3.5-9B test run)

held = json.load(open("data/eval/heldout/flight.json"))
labels = np.array([u["idxs"] for u in held["user_idxs"]])  # (U, S)
U, S = labels.shape

# correct[m, k, u, s] in {0, 1}
correct = np.zeros((len(MODELS), 6, U, S), dtype=np.uint8)
for i, m in enumerate(MODELS):
    p = Path(RUNS[m]) / "predictions.jsonl"
    for line in open(p) if p.exists() else gzip.open(f"{p}.gz", "rt"):
        d = json.loads(line)
        correct[i, d["n_obs"], d["user"], d["set"]] = d["rec"] == labels[d["user"], d["set"]]
full = correct.mean((2, 3))  # (M, 6)
full_gain = full[:, 5] - full[:, 0]


def subsample(rng, n_sets):
    """-> (REPS, M, 6) accuracies on REPS random subsets of RATIO*n_sets users x n_sets sets."""
    n_users = min(U, RATIO * n_sets)
    out = np.empty((REPS, len(MODELS), 6))
    for r in range(REPS):
        us = rng.choice(U, n_users, replace=False)
        ss = rng.choice(S, n_sets, replace=False)
        out[r] = correct[:, :, us][:, :, :, ss].mean((2, 3))
    return out


def hours(budget):
    return budget * 5 * SEC_PER_PROMPT / 3600  # n_obs=0 is deduplicated to n_sets prompts, so ~free


rng = np.random.default_rng(SEED)
budgets, acc_err, gain_err, bands = [], [], [], {}
for ns in SETS:
    est = subsample(rng, ns)
    budgets.append(min(U, RATIO * ns) * ns)
    # 95th percentile of the worst error over all models and n_obs per subsample
    acc_err.append(np.percentile(np.abs(est - full).max((1, 2)), 95))
    gain_err.append(np.percentile(np.abs(est[:, :, 5] - est[:, :, 0] - full_gain).max(1), 95))
    if ns in BANDS:
        bands[ns] = est[:, MODELS.index(BAND_MODEL)]
    print(f"{RATIO * ns:4} users x {ns:3} sets = {budgets[-1]:6} prompts/n_obs, "
          f"{hours(budgets[-1]):5.1f} h: acc ±{acc_err[-1]:.3f}, gain ±{gain_err[-1]:.3f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

ax1.plot(budgets, acc_err, "o-", label="accuracy (worst model & n_obs)")
ax1.plot(budgets, gain_err, "s--", label="gain acc$_5$ − acc$_0$ (worst model)")
for b, e, ns in zip(budgets, acc_err, SETS):
    ax1.annotate(f"{min(U, RATIO * ns)}×{ns}", (b, e), textcoords="offset points", xytext=(4, 6), fontsize=7)
ax1.set_xscale("log")
ax1.set_xlabel("eval prompts per n_obs (users × sets)")
ax1.set_ylabel("95th percentile |subsample − full|")
ax1.set_title(f"Subsample error, {RATIO} users per set ({REPS} draws, seed {SEED})")
ax1.grid(alpha=0.3, which="both")
ax1.legend()
top = ax1.secondary_xaxis("top", functions=(hours, lambda h: h * 3600 / (5 * SEC_PER_PROMPT)))
top.set_xlabel("thinking-mode runtime on one L40S [h]")

x = np.arange(6)
for ns, est in bands.items():
    lo, hi = np.percentile(est, [2.5, 97.5], axis=0)
    ax2.fill_between(x, lo, hi, alpha=0.25, label=f"{min(U, RATIO * ns)}×{ns} users×sets (95%)")
ax2.plot(x, full[MODELS.index(BAND_MODEL)], "k.-", label="full 624×100")
ax2.set_xlabel("n_obs (interaction rounds)")
ax2.set_ylabel("accuracy")
ax2.set_title(f"{BAND_MODEL}, non-thinking: subsample spread")
ax2.grid(alpha=0.3)
ax2.legend(fontsize=8)

fig.tight_layout()
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/sampling.png", dpi=150)
print("wrote figures/sampling.png")
