# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "matplotlib"]
# ///
"""Text vs. diagrams per model, scored on exactly the same users and option sets.

For every complete diagrams run in runs/, the model's full text run (paper prompt, no thinking) is scored on the
diagram run's users and sets, so the two curves of a panel differ only in how the flights are shown.
Intervals: the 95 % interval for new users and new option sets of make_report.py (ci() there, README "Error
bars"), computed from the users x sets grid of 0/1 correctness; for the gain and for text minus diagrams from the
cell-wise difference of two grids (paired).

  uv run plot_formats.py   # or python plot_formats.py with numpy + matplotlib
  -> figures/formats.png (per model), figures/formats_gain.png, figures/formats_by_model.png (per format, all models),
     figures/formats_subset_check.png (Qwen3.5-9B: subset vs. full grid), figures/formats_thinking.png (thinking vs.
     no thinking vs. diagrams for models with a thinking run), figures/formats.json (the plotted numbers)
"""

import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

TEXT, DIAG = "#257de0", "#f47230"  # categorical slots 1 and 2 of the validated default palette
# one fixed colour per model (palette slots 1-4, in NAMES order)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
NAMES = {"Qwen3.5-9B": "Qwen3.5-9B", "gemma-4-12B-it": "Gemma 4 12B", "gemma-4-26B-A4B-it": "Gemma 4 26B MoE",
         "Qwen4-35B-A3B": "Qwen4 35B MoE"}

held = json.load(open("data/eval/heldout/flight.json"))
labels = np.array([u["idxs"] for u in held["user_idxs"]])


def load(run):
    """(manifest, stats, correct[n_obs, user, set] over the full grid with NaN where the run has no prediction)."""
    m, s = json.load(open(run / "manifest.json")), json.load(open(run / "stats.json"))
    c = np.full((6, *labels.shape), np.nan)
    for line in gzip.open(run / "predictions.jsonl.gz", "rt"):
        d = json.loads(line)
        c[d["n_obs"], d["user"], d["set"]] = d["rec"] == labels[d["user"], d["set"]]
    return m, s, c


runs = [load(p.parent) for p in sorted(Path("runs").glob("*/manifest.json"))
        if json.load(open(p))["status"] == "complete" and (p.parent / "predictions.jsonl.gz").exists()]
plain = lambda m: not m["thinking"] and (m.get("prompt") or "paper") == "paper"  # noqa: E731
text = {m["model"]: c for m, s, c in runs if plain(m) and (m.get("format") or "text") == "text"}
subset = None  # users and sets of the diagram runs (the same seeded subset for every model)
pairs = []  # (model, text correct, diagrams correct), both cut to the diagram run's users x sets
for m, s, c in runs:
    if plain(m) and m.get("format") == "diagrams" and m["model"] in text:
        cut = np.ix_(range(6), s["users"], s["sets"])
        subset = subset or cut
        pairs.append((m["model"], text[m["model"]][cut], c[cut], len(s["users"]), len(s["sets"])))
pairs.sort(key=lambda p: list(NAMES).index(p[0].split("/")[-1]) if p[0].split("/")[-1] in NAMES else 99)

def ci(d):
    """95 % half-width of the mean of a users x sets grid (0/1 correctness or a paired difference of two grids).
    Same formula as ci() in make_report.py: 1.96 * sqrt(s_users^2/U + s_sets^2/S - s_cell^2/(U*S))."""
    u, s = d.shape
    rows, cols = d.mean(1), d.mean(0)
    cell = ((d - rows[:, None] - cols[None] + d.mean()) ** 2).sum() / ((u - 1) * (s - 1))
    return 1.96 * np.sqrt(max(rows.var(ddof=1) / u + cols.var(ddof=1) / s - cell / (u * s), 0))


def pm(d):
    """[mean, low, high] of a grid in % (or pp)."""
    m, h = 100 * d.mean(), 100 * ci(d)
    return [round(float(v), 2) for v in (m, m - h, m + h)]


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


numbers, x = {}, np.arange(6)
fig, axes = plt.subplots(1, len(pairs), figsize=(3.3 * len(pairs) + 0.6, 4.2), sharey=True)
for ax, (model, ct, cd, n_u, n_s) in zip(np.atleast_1d(axes), pairs):
    name = NAMES.get(model.split("/")[-1], model.split("/")[-1])
    for c, col, lab in ((ct, TEXT, "text"), (cd, DIAG, "diagrams")):
        acc = 100 * c.mean((1, 2))
        half = np.array([100 * ci(c[k]) for k in x])
        ax.fill_between(x, acc - half, acc + half, color=col, alpha=0.15, lw=0)
        ax.plot(x, acc, "-o", color=col, lw=2, ms=5, mec="white", mew=1, label=lab)
        ax.annotate(f"{lab}  {acc[-1]:.1f}", (5, acc[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    numbers[name] = {
        "users": n_u, "sets": n_s,
        "text": [pm(ct[k]) for k in x], "diagrams": [pm(cd[k]) for k in x],  # [accuracy, low, high] per n_obs
        "gain_text": pm(ct[5] - ct[0]), "gain_diagrams": pm(cd[5] - cd[0]),
        "text_minus_diagrams_n_obs5": pm(ct[5] - cd[5]),
        "gain_text_minus_gain_diagrams": pm((ct[5] - ct[0]) - (cd[5] - cd[0])),
    }
    ax.hlines(100 / 3, -0.3, 5.3, color=MUTED, lw=1, ls=(0, (2, 3)))  # stops before the end labels
    ax.set_title(name, loc="left", fontsize=11, color=INK)
    ax.set_xticks(x)
    ax.set_xlim(-0.3, 7.6)
    ax.set_xlabel("feedback rounds seen", color=MUTED, fontsize=9)
    style(ax)
ax0 = np.atleast_1d(axes)[0]
ax0.set_ylabel("accuracy on held-out offers (%)", color=MUTED, fontsize=9)
np.atleast_1d(axes)[-1].text(5.3, 100 / 3 - 0.4, "chance (33.3)", va="top", ha="right", fontsize=8, color=MUTED)
ax0.legend(frameon=False, fontsize=9, loc="upper left")
n_u, n_s = pairs[0][3], pairs[0][4]
fig.suptitle("With text the models learn from feedback; with diagrams they stay near chance",
             x=0.01, ha="left", fontsize=13, color=INK)
fig.text(0.01, 0.005, f"Flight task (Qiu et al. 2026), no thinking, greedy answer. Both curves on the same {n_u} users × "
         f"{n_s} option sets. Bands: 95 % interval for new users and new option sets.", fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 1, 0.94))
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/formats.png", dpi=200)
plt.close(fig)

# Gain from feedback (n_obs 5 minus n_obs 0), paired intervals.
fig, ax = plt.subplots(figsize=(7.5, 0.95 * len(numbers) + 1.6))
y = np.arange(len(numbers))[::-1]
for yi, (name, d) in zip(y, numbers.items()):
    for off, key, col in ((0.17, "gain_text", TEXT), (-0.17, "gain_diagrams", DIAG)):
        g, lo, hi = d[key]
        ax.barh(yi + off, g, height=0.3, color=col, lw=0)
        ax.plot([lo, hi], [yi + off] * 2, color=INK, lw=1.2, solid_capstyle="butt")
        ax.text(max(hi, 0) + 0.4, yi + off, f"{g:+.1f} pp", va="center", fontsize=9, color=INK)
ax.set_yticks(y, list(numbers), fontsize=10, color=INK)
ax.axvline(0, color=MUTED, lw=1)
ax.set_xlabel("accuracy gain from 0 to 5 feedback rounds (percentage points)", color=MUTED, fontsize=9)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=TEXT, label="text"),
                   plt.Rectangle((0, 0), 1, 1, color=DIAG, label="diagrams")],
          frameon=False, fontsize=9, loc="lower right")
ax.set_title("Feedback helps with text, hardly with diagrams", loc="left", fontsize=13, color=INK, pad=12)
style(ax)
ax.grid(axis="y", visible=False)
ax.grid(axis="x", color=GRID, lw=0.8)
fig.text(0.01, 0.01, f"Same {n_u} users × {n_s} option sets for both formats. Lines: 95 % interval of the paired difference.",
         fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig("figures/formats_gain.png", dpi=200)
Path("figures/formats.json").write_text(json.dumps(numbers, indent=1))
for name, d in numbers.items():
    print(name.ljust(16), *(f"{k} {v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]" for k, v in d.items() if k.startswith(("gain", "text_minus"))), sep="  ")


# One panel per format, every model that has a diagrams run in it. Text runs are cut to the diagram subset, so the
# two panels show the same users and option sets.
short = lambda model: model.split("/")[-1]  # noqa: E731
order = {k: i for i, k in enumerate(NAMES)}
panels = [
    ("Text", [(m, ct) for m, ct, _, _, _ in pairs]),
    ("Diagrams", [(m, cd) for m, _, cd, _, _ in pairs]),
]
fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), sharey=True)
for ax, (title, series) in zip(axes, panels):
    ends = []
    for model, c in series:
        col = SERIES[order[short(model)]]
        acc = 100 * c.mean((1, 2))
        half = np.array([100 * ci(c[k]) for k in x])
        ax.errorbar(x, acc, yerr=half, fmt="none", ecolor=col, elinewidth=1, alpha=0.55)
        ax.plot(x, acc, "-o", color=col, lw=2, ms=5, mec="white", mew=1)
        ends.append([acc[-1], f"{NAMES[short(model)]}  {acc[-1]:.1f}", col])
    ends.sort(key=lambda e: e[0])
    for prev, cur in zip(ends, ends[1:]):  # push end labels apart where the curves end close together
        cur[0] = max(cur[0], prev[0] + 1.25)
    for (ylab, label, col), (yreal, *_ ) in zip(ends, sorted(e2 for e2 in [[100 * c[5].mean()] for _, c in series])):
        ax.plot([5.12, 5.38], [yreal, ylab], color=col, lw=1)
        ax.text(5.45, ylab, label, va="center", fontsize=9, color=INK)
    ax.hlines(100 / 3, -0.3, 5.05, color=MUTED, lw=1, ls=(0, (2, 3)))
    ax.set_title(title, loc="left", fontsize=12, color=INK)
    ax.set_xticks(x)
    ax.set_xlim(-0.3, 8.3)
    ax.set_xlabel("feedback rounds seen", color=MUTED, fontsize=9)
    style(ax)
axes[0].set_ylabel("accuracy on held-out offers (%)", color=MUTED, fontsize=9)
axes[1].text(2.15, 100 / 3 - 0.45, "chance (33.3)", va="top", fontsize=8, color=MUTED)
fig.suptitle("With text every model improves with feedback; with diagrams all stay near chance", x=0.01, ha="left", fontsize=13, color=INK)
fig.text(0.01, 0.005, f"Flight task (Qiu et al. 2026), no thinking, greedy answer, same {n_u} users × {n_s} option sets in both "
         "panels. Bars: 95 % interval for new users and new option sets.",
         fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 1, 0.94))
fig.savefig("figures/formats_by_model.png", dpi=200)


# Subset check for Qwen3.5-9B. Left: the full text run scored on all 624 x 100 cases and on the subset, i.e. the
# effect of the subset alone (same answers). Right: the diagrams subset run against the earlier full diagrams run
# of benchmarks/visual (624 x 100, same conversations, different runner and vLLM version, no per-case predictions).
import csv  # noqa: E402

q = next((p for p in pairs if short(p[0]) == "Qwen3.5-9B"), None)
ref = Path("../visual/results/ada-qwen35-9b-bf16/metrics.csv")
if q and ref.exists():
    full_diag = np.array([100 * float(r["accuracy"]) for r in csv.DictReader(open(ref)) if r["format"] == "diagrams"])
    full_text = 100 * np.nanmean(text[q[0]], axis=(1, 2))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    check = {}
    for ax, title, full, c, col, full_lab in (
        (axes[0], "Text: one run, scored on the full grid and on the subset", full_text, q[1], TEXT, "full 624 × 100"),
        (axes[1], "Diagrams: subset run and the earlier full run", full_diag, q[2], DIAG, "full 624 × 100 (earlier run)"),
    ):
        acc = 100 * c.mean((1, 2))
        half = np.array([100 * ci(c[k]) for k in x])
        ax.fill_between(x, acc - half, acc + half, color=col, alpha=0.15, lw=0)
        ax.plot(x, full, "-o", color=INK, lw=2, ms=5, mec="white", mew=1, label=full_lab)
        ax.plot(x, acc, "-o", color=col, lw=2, ms=5, mec="white", mew=1, label=f"subset {n_u} × {n_s}, 95 % interval")
        for k in x:
            ax.annotate(f"{acc[k] - full[k]:+.1f}", (k, max(acc[k] + half[k], full[k])), xytext=(0, 7),
                        textcoords="offset points", ha="center", fontsize=8, color=INK)
        check[title.split(":")[0].lower()] = {"full": full.round(2).tolist(), "subset": acc.round(2).tolist(),
                                              "subset_half_width": half.round(2).tolist()}
        ax.hlines(100 / 3, -0.3, 5.3, color=MUTED, lw=1, ls=(0, (2, 3)))
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xticks(x)
        ax.set_xlim(-0.3, 5.3)
        ax.set_xlabel("feedback rounds seen", color=MUTED, fontsize=9)
        ax.legend(frameon=False, fontsize=9, loc="lower right")
        style(ax)
    axes[0].set_ylabel("accuracy on held-out offers (%)", color=MUTED, fontsize=9)
    fig.suptitle("Qwen3.5-9B: how far is the 174 × 58 subset from the full benchmark?", x=0.01, ha="left", fontsize=13, color=INK)
    fig.text(0.01, 0.005, "Small numbers: subset minus full, in percentage points. Dotted: chance. The full diagrams run used "
             "another runner (same conversations) and vLLM 0.34; it has no per-case predictions, so no interval.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig("figures/formats_subset_check.png", dpi=200)
    numbers["Qwen3.5-9B"]["subset_check"] = check
    Path("figures/formats.json").write_text(json.dumps(numbers, indent=1))
    for k, v in check.items():
        print(k, "full", v["full"], "subset", v["subset"], "±", v["subset_half_width"])


# Thinking: for every complete text thinking run with predictions, the same model without thinking and with
# diagrams on the thinking run's users and sets, plus the Bayesian Assistant (full grid, references/flight.json).
THINK = "#6a4ce2"  # palette slot 7 (violet); text and diagrams keep their colours
bayes = json.load(open("references/flight.json"))["bayesian_assistant"]
diag = {m["model"]: c for m, s_, c in runs if plain(m) and m.get("format") == "diagrams"}
for m, s_, c in runs:
    if not (m["thinking"] and (m.get("format") or "text") == "text" and m["model"] in text):
        continue
    cut = np.ix_(range(6), s_["users"], s_["sets"])
    if np.isnan(c[cut]).any():  # only some rounds were run: shown in slide_text_vs_diagrams.png instead
        continue
    name = NAMES.get(short(m["model"]), short(m["model"]))
    effort = (m.get("chat_template_kwargs") or {}).get("reasoning_effort")
    series = [(f"text, thinking{f' ({effort} effort)' if effort else ''}", c[cut], THINK), ("text, no thinking", text[m["model"]][cut], TEXT)]
    if m["model"] in diag and not np.isnan(diag[m["model"]][cut]).any():
        series.append(("diagrams, no thinking", diag[m["model"]][cut], DIAG))
    fig, ax = plt.subplots(figsize=(8.6, 5))
    ax.plot(x, [100 * bayes["values"][str(k)] for k in x], "--o", color=INK, lw=1.5, ms=4)
    ax.text(5.15, 100 * bayes["values"]["5"], f"{bayes['label']}  {100 * bayes['values']['5']:.1f}\n(upper bound, full grid)",
            va="center", fontsize=9, color=INK)
    think_numbers = {}
    for lab, g, col in series:
        acc = 100 * g.mean((1, 2))
        half = np.array([100 * ci(g[k]) for k in x])
        ax.fill_between(x, acc - half, acc + half, color=col, alpha=0.15, lw=0)
        ax.plot(x, acc, "-o", color=col, lw=2, ms=5, mec="white", mew=1)
        ax.text(5.15, acc[-1], f"{lab}  {acc[-1]:.1f}", va="center", fontsize=9, color=INK)
        think_numbers[lab] = [pm(g[k]) for k in x]
    t, n = series[0][1], series[1][1]
    think_numbers["thinking_minus_no_thinking"] = [pm(t[k] - n[k]) for k in x]
    think_numbers["gain_thinking_minus_gain_no_thinking"] = pm((t[5] - t[0]) - (n[5] - n[0]))
    tok = s_["eval"]["5"].get("think_tokens") or {}
    ax.hlines(100 / 3, -0.3, 5.1, color=MUTED, lw=1, ls=(0, (2, 3)))
    ax.text(5.1, 100 / 3 - 1.6, "chance (33.3)", va="top", ha="right", fontsize=8, color=MUTED)
    ax.set_xticks(x)
    ax.set_xlim(-0.3, 8.6)
    ax.set_xlabel("feedback rounds seen", color=MUTED, fontsize=9)
    ax.set_ylabel("accuracy on held-out offers (%)", color=MUTED, fontsize=9)
    ax.set_title(f"{name}: thinking adds about {100 * (t[5] - n[5]).mean():.0f} points on text, far below the Bayesian upper bound",
                 loc="left", fontsize=12, color=INK, pad=10)
    style(ax)
    fig.text(0.01, 0.01, f"Same {len(s_['users'])} users × {len(s_['sets'])} option sets for the three model curves; bands: 95 % interval for new users "
             f"and sets.\nThoughts at round 5: {tok.get('mean', 0):.0f} tokens on average, "
             f"{100 * s_['eval']['5'].get('think_truncated', 0):.1f} % cut off at the {m['think_budget']}-token budget.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig("figures/formats_thinking.png", dpi=200)
    numbers.setdefault(name, {})["thinking"] = think_numbers
    Path("figures/formats.json").write_text(json.dumps(numbers, indent=1))
    print(name, "thinking - no thinking at n_obs 5:", think_numbers["thinking_minus_no_thinking"][5])


# Slide figures (larger type): one model as the example, and the position-copying check behind the flat diagram curves.
def preds(run):
    p = np.full((6, *labels.shape), -1)
    for line in gzip.open(run / "predictions.jsonl.gz", "rt"):
        d = json.loads(line)
        p[d["n_obs"], d["user"], d["set"]] = d["rec"]
    return p


HERO = "Qwen4-35B-A3B"
DIAG_THINK = "#b8430f"  # darker step of the diagrams orange
for model, ct, cd, n_u, n_s in pairs:
    if short(model) != HERO:
        continue
    # Styled like the report's accuracy panel next to it on the slide: 7.4 x 5.2 in, 14 pt type, bold end labels
    # in the line's colour, grey left and bottom axes.
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    end = lambda y, t, col: ax.text(5.2, y, t, va="center", fontsize=14, color=col, weight="bold")  # noqa: E731
    ax.plot(x, [100 * bayes["values"][str(k)] for k in x], "-o", color=INK, lw=2.5, ms=7)
    end(100 * bayes["values"]["5"], f"Bayesian  {100 * bayes['values']['5']:.1f}", INK)
    for g, col, lab in ((ct, TEXT, "Text"), (cd, DIAG, "Diagrams")):
        acc = 100 * g.mean((1, 2))
        half = np.array([100 * ci(g[k]) for k in x])
        ax.fill_between(x, acc - half, acc + half, color=col, alpha=0.15, lw=0)
        ax.plot(x, acc, "-o", color=col, lw=2.5, ms=8, mec="white", mew=1.5)
        end(acc[-1], f"{lab}  {acc[-1]:.1f}", col)
    for m, s_, c in runs:  # thinking runs of the same model; dotted if only some rounds were run
        fmt = m.get("format") or "text"
        if m["thinking"] and m["model"] == model and fmt in ("text", "diagrams"):
            tcol, tlab = (THINK, "Text") if fmt == "text" else (DIAG_THINK, "Diagrams")
            g = c[subset]
            ks = [k for k in x if not np.isnan(g[k]).any()]
            acc = np.array([100 * g[k].mean() for k in ks])
            half = np.array([100 * ci(g[k]) for k in ks])
            effort = (m.get("chat_template_kwargs") or {}).get("reasoning_effort")
            if len(ks) == 6:
                ax.fill_between(ks, acc - half, acc + half, color=tcol, alpha=0.15, lw=0)
            else:  # no band between rounds that were not run
                ax.errorbar(ks, acc, half, fmt="none", ecolor=tcol, elinewidth=2, capsize=4)
            ax.plot(ks, acc, "-o" if len(ks) == 6 else ":o", color=tcol, lw=2.5, ms=8, mec="white", mew=1.5)
            end(acc[-1], f"{tlab} + thinking{f' ({effort})' if effort else ''}  {acc[-1]:.1f}", tcol)
    ax.axhline(100 / 3, color=MUTED, lw=1, ls=(0, (2, 3)))
    ax.text(2.5, 100 / 3 - 0.8, "chance 33.3", va="top", ha="center", fontsize=12, color=MUTED)
    ax.set_xticks(x)
    ax.set_xlim(-0.25, 11.6)
    ax.set_ylim(25, 86)
    ax.set_xlabel("Round (interactions with feedback)", color=INK, fontsize=14, x=0.23)
    ax.set_ylabel("Accuracy (%)", color=MUTED, fontsize=14)
    ax.set_title(f"Newer model: {HERO.split('-A')[0]} (our runs)", loc="left", fontsize=15, color=INK, pad=10)
    style(ax)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(labelsize=14, colors=INK)
    fig.text(0.02, 0.01, f"Same {n_u} users × {n_s} option sets for the model curves, bands: 95 % interval.\n"
             "Bayesian on the full benchmark. Dotted: only rounds 0 and 5 run.", fontsize=9.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig("figures/slide_text_vs_diagrams.png", dpi=200)

# How often the recommendation has the same flight number (1/2/3) as the flight the user chose in the last feedback
# round, rounds 1-5. The numbering is arbitrary, so anything above the base rate is copying, not learning.
last = np.array([[json.loads(line)["rounds"][k]["user_idx"] for k in range(5)] for line in open("data/eval/interaction/flight.jsonl")])
copy = {}
for p in sorted(Path("runs").glob("*/manifest.json")):
    m = json.load(open(p))
    fmt = m.get("format") or "text"
    if m["status"] == "complete" and plain(m) and fmt in ("text", "diagrams") and short(m["model"]) in NAMES and subset:
        pr = preds(p.parent)[subset][1:]
        if (pr >= 0).all():
            copy[NAMES[short(m["model"])], fmt] = 100 * float((pr == last[subset[1].ravel()].T[:, :, None]).mean())
base = 100 * float((labels[subset[1:]][None] == last[subset[1].ravel()].T[:, :, None]).mean())
names = [n for n in NAMES.values() if (n, "text") in copy and (n, "diagrams") in copy]
fig, ax = plt.subplots(figsize=(9, 4.6))
for j, (fmt, col) in enumerate((("text", TEXT), ("diagrams", DIAG))):
    v = [copy[n, fmt] for n in names]
    b = ax.bar(np.arange(len(names)) + (j - 0.5) * 0.38, v, 0.36, color=col, label=fmt.capitalize())
    ax.bar_label(b, fmt="%.0f", fontsize=12, color=INK, padding=2)
ax.axhline(base, color=MUTED, lw=1, ls=(0, (2, 3)))
ax.text(len(names) - 0.55, base, f"if the model\nignored it  {base:.0f}", va="center", fontsize=10, color=MUTED)
ax.set_xlim(-0.6, len(names) + 0.25)
ax.set_xticks(range(len(names)), names, fontsize=12, color=INK)
ax.set_ylim(0, 100)
ax.set_ylabel("Same flight number as the\nuser's last choice (%)", color=INK, fontsize=12)
ax.legend(frameon=False, fontsize=12, loc="upper right", ncols=2)
style(ax)
ax.tick_params(labelsize=12, colors=INK)
fig.text(0.01, 0.01, f"Rounds 1-5, {len(subset[1].ravel())} users × {len(subset[2].ravel())} option sets. The numbering of the three flights is arbitrary.", fontsize=9, color=MUTED)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig("figures/slide_position_copying.png", dpi=200)
numbers["position_copying"] = {"base_rate": round(base, 1), **{f"{n} / {f}": round(v, 1) for (n, f), v in copy.items()}}
Path("figures/formats.json").write_text(json.dumps(numbers, indent=1))
print("position copying", numbers["position_copying"])


# Backup slide: every full text run (paper prompt, no thinking) on the whole benchmark, with the Bayesian Assistant.
ALL = {"Qwen2.5-7B-Instruct": ("Qwen 2.5 7B", "#8bb8ee"), "Qwen2.5-32B-Instruct": ("Qwen 2.5 32B", "#1f5fb0"),
       "Qwen3.5-9B": ("Qwen 3.5 9B", "#00a383"), "gemma-4-12B-it": ("Gemma 4 12B", "#f4a271"),
       "gemma-4-26B-A4B-it": ("Gemma 4 26B-A4B", "#d2551c"), "Qwen4-35B-A3B": ("Qwen 4 35B-A3B", THINK)}
fig, ax = plt.subplots(figsize=(10, 5.6))
ends = [(100 * bayes["values"]["5"], bayes["label"], INK)]
ax.plot(x, [100 * bayes["values"][str(k)] for k in x], "-o", color=INK, lw=2.5, ms=7, mec="white", mew=1)
for model, c in text.items():
    if short(model) in ALL and not np.isnan(c).any():
        name, col = ALL[short(model)]
        acc = 100 * c.mean((1, 2))
        ax.plot(x, acc, "-o", color=col, lw=2.5, ms=7, mec="white", mew=1)
        ends.append((acc[-1], name, col))
y_lab = -1e9
for y, name, col in sorted(ends):  # labels at the line ends, pushed apart where the values are close
    y_lab = max(y, y_lab + 2.6)
    ax.annotate(f"{name}  {y:.1f}", (5, y), xytext=(5.35, y_lab), va="center", fontsize=12, color=INK,
                arrowprops={"arrowstyle": "-", "color": col, "lw": 1.2, "shrinkA": 0, "shrinkB": 0})
ax.axhline(100 / 3, color=MUTED, lw=1, ls=(0, (4, 3)))
ax.text(0.05, 100 / 3 - 1, "Random (33%)", va="top", fontsize=10, color=MUTED)
ax.set_xticks(x)
ax.set_xlim(-0.2, 7.2)
ax.set_ylim(28, 86)
ax.set_xlabel("Rounds of feedback seen", color=INK, fontsize=13)
ax.set_ylabel("Accuracy (%)", color=INK, fontsize=13)
ax.set_title("Accuracy per round: models stay far below the Bayesian Assistant", loc="left", fontsize=14, color=INK, pad=10)
style(ax)
ax.tick_params(labelsize=12, colors=INK)
fig.tight_layout()
fig.savefig("figures/slide_all_text_models.png", dpi=200)


# Prompt variants (text, no thinking): per model, the paper prompt against every other --prompt on the cases of the
# variant runs. Same style as slide_text_vs_diagrams.png.
PROMPTS = {"paper": ("Paper prompt", TEXT), "clear": ("Clear", "#00b894"), "clear-details": ("Clear + details", "#0a7d68")}
variants = {}
for m, s_, c in runs:
    pr = m.get("prompt") or "paper"
    if pr != "paper" and not m["thinking"] and (m.get("format") or "text") == "text" and m["model"] in text:
        variants.setdefault(m["model"], []).append((pr, s_, c))
for model, vs in variants.items():
    s0 = vs[0][1]
    assert all(v[1]["users"] == s0["users"] and v[1]["sets"] == s0["sets"] for v in vs), "prompt runs on different cases"
    cut = np.ix_(range(6), s0["users"], s0["sets"])
    name = NAMES.get(short(model), short(model))
    series = [("paper", text[model][cut])] + sorted(((pr, c[cut]) for pr, _, c in vs), key=lambda t: list(PROMPTS).index(t[0]))
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    end = lambda y, t, col: ax.text(5.2, y, t, va="center", fontsize=14, color=col, weight="bold")  # noqa: E731
    ax.plot(x, [100 * bayes["values"][str(k)] for k in x], "-o", color=INK, lw=2.5, ms=7)
    end(100 * bayes["values"]["5"], f"Bayesian  {100 * bayes['values']['5']:.1f}", INK)
    for pr, g in series:
        lab, col = PROMPTS[pr]
        acc = 100 * g.mean((1, 2))
        half = np.array([100 * ci(g[k]) for k in x])
        ax.fill_between(x, acc - half, acc + half, color=col, alpha=0.15, lw=0)
        ax.plot(x, acc, "-o", color=col, lw=2.5, ms=8, mec="white", mew=1.5)
        end(acc[-1], f"{lab}  {acc[-1]:.1f}", col)
        if pr != "paper":
            numbers.setdefault(name, {})[f"prompt_{pr}_minus_paper"] = [pm(g[k] - series[0][1][k]) for k in x]
    ax.axhline(100 / 3, color=MUTED, lw=1, ls=(0, (2, 3)))
    ax.text(2.5, 100 / 3 - 0.8, "chance 33.3", va="top", ha="center", fontsize=12, color=MUTED)
    ax.set_xticks(x)
    ax.set_xlim(-0.25, 9.3)
    ax.set_ylim(25, 86)
    ax.set_xlabel("Round (interactions with feedback)", color=INK, fontsize=14, x=0.28)
    ax.set_ylabel("Accuracy (%)", color=MUTED, fontsize=14)
    ax.set_title(f"{name}: feedback wording (text, no thinking)", loc="left", fontsize=15, color=INK, pad=10)
    style(ax)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(labelsize=14, colors=INK)
    fig.text(0.02, 0.01, f"Same {len(s0['users'])} users × {len(s0['sets'])} option sets for the model curves, bands: 95 % interval.\n"
             "Bayesian on the full benchmark.", fontsize=9.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(f"figures/slide_prompts_{short(model).lower()}.png", dpi=200)
Path("figures/formats.json").write_text(json.dumps(numbers, indent=1))


# Thinking with diagrams: Qwen3.5-9B on 40 users x 58 option sets with the visual runner (branch main, think budget
# 8192). Only per-round totals exist there, so no bands; its bootstrap intervals for the differences go in the footer.
import csv  # noqa: E402

src = Path("../visual/results/ada-qwen35-9b-thinking-8192-four-formats-40")
if src.exists():
    tab = {(r["format"], int(r["n_obs"])): r for r in csv.DictReader(open(src / "paired-comparison.csv"))}
    cut = json.load(open(src / "diagnostics.json"))["thinking"]["truncated_rate"]
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    end = lambda y, t, col: ax.text(5.2, y, t, va="center", fontsize=14, color=col, weight="bold")  # noqa: E731
    ax.plot(x, [100 * bayes["values"][str(k)] for k in x], "-o", color=INK, lw=2.5, ms=7)
    end(100 * bayes["values"]["5"], f"Bayesian  {100 * bayes['values']['5']:.1f}", INK)
    ends_ = []
    for fmt, col, lab in (("text", TEXT, "Text"), ("diagrams", DIAG, "Diagrams")):
        for key, ls, suffix in (("thinking_8192_accuracy", "-", " + thinking"), ("without_thinking_accuracy", "--", "")):
            acc = [100 * float(tab[fmt, k][key]) for k in x]
            ax.plot(x, acc, ls + "o", color=col, lw=2.5, ms=8, mec="white", mew=1.5, alpha=1 if suffix else 0.6)
            ends_.append((acc[-1], f"{lab}{suffix}  {acc[-1]:.1f}", col))
    y_lab = -1e9
    for y, t, col in sorted(ends_):  # end labels pushed apart where the values are close
        y_lab = max(y, y_lab + 3.6)
        end(y_lab, t, col)
    ax.axhline(100 / 3, color=MUTED, lw=1, ls=(0, (2, 3)))
    ax.text(2.5, 100 / 3 - 0.8, "chance 33.3", va="top", ha="center", fontsize=12, color=MUTED)
    ax.set_xticks(x)
    ax.set_xlim(-0.25, 9.3)
    ax.set_ylim(25, 86)
    ax.set_xlabel("Round (interactions with feedback)", color=INK, fontsize=14, x=0.28)
    ax.set_ylabel("Accuracy (%)", color=MUTED, fontsize=14)
    ax.set_title("Qwen3.5-9B: thinking on text and diagrams", loc="left", fontsize=15, color=INK, pad=10)
    style(ax)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(labelsize=14, colors=INK)
    d = tab["diagrams", 5]
    fig.text(0.02, 0.01, f"Same 40 users × 58 option sets for the model curves. Dashed: no thinking. Thinking budget 8,192 tokens,\n"
             f"{100 * cut:.0f} % of thoughts cut off. Round 5, diagrams: thinking {float(d['thinking_8192_vs_without_thinking_pp']):+.1f} pp "
             f"[{float(d['thinking_8192_vs_without_thinking_bootstrap_low_pp']):.1f}, {float(d['thinking_8192_vs_without_thinking_bootstrap_high_pp']):.1f}]; "
             f"vs. text {float(d['thinking_8192_vs_text_pp']):+.1f} pp [{float(d['thinking_8192_vs_text_bootstrap_low_pp']):.1f}, "
             f"{float(d['thinking_8192_vs_text_bootstrap_high_pp']):.1f}].", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig("figures/slide_thinking_diagrams_qwen3.5-9b.png", dpi=200)


# Describe-first (two-step) pilot, Qwen3.5-9B, no thinking, 40 users x 50 option sets: the model first writes each
# diagram card out as text, then plays the task on its own descriptions. Numbers computed from the pilot's per-case
# rows (experiments/feedback_format_results/qwen35.jsonl, paper format, and experiments/two_step_results/
# two_step.jsonl; untracked, see experiments/two_step_vllm.py): accuracy and the same 95 % interval as ci() above
# per round, and for rounds 1-5 how often the answer has the number of the user's last choice.
PILOT = {  # label: (colour, accuracy 0..5, half-width 0..5, copies last number 1..5)
    "Text": (TEXT, [32.3, 34.5, 36.9, 36.2, 36.6, 38.4], [7.6, 6.3, 6.3, 6.6, 6.9, 6.3], [52, 51, 44, 52, 61]),
    "Diagrams": (DIAG, [32.4, 39.2, 35.6, 35.8, 34.7, 34.1], [6.6, 3.8, 3.7, 3.5, 3.4, 3.2], [74, 75, 85, 87, 93]),
    "Diagrams, described first": ("#00b894", [31.8, 34.4, 37.6, 36.4, 35.9, 38.5], [7.2, 5.6, 5.9, 6.1, 6.5, 6.2], [54, 50, 47, 53, 60]),
}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.6, 5.2))
for lab, (col, acc, half, rep) in PILOT.items():
    acc, half = np.array(acc), np.array(half)
    a1.plot(x, acc, "-o", color=col, lw=2.5, ms=8, mec="white", mew=1.5)
    a2.plot(x[1:], rep, "-o", color=col, lw=2.5, ms=8, mec="white", mew=1.5)
for ax, key, dy in ((a1, 1, {"Text": -1.3, "Diagrams, described first": 1.3}), (a2, 3, {"Text": 2.5, "Diagrams, described first": -2.5})):
    for lab, v in PILOT.items():
        y = v[key][-1]
        ax.text(5.2, y + dy.get(lab, 0), f"{lab.replace(', described', chr(10) + 'described')}  {y:.{2 - key // 2}f}".replace(".0", "") if key == 3
                else f"{lab.replace(', described', chr(10) + 'described')}  {y:.1f}", va="center", fontsize=13, color=v[0], weight="bold", linespacing=0.95)
    ax.axhline(100 / 3, color=MUTED, lw=1, ls=(0, (2, 3)))
    ax.set_xticks(x)
    ax.set_xlim(-0.25, 8.4)
    ax.set_xlabel("Round (interactions with feedback)", color=INK, fontsize=14, x=0.3)
    style(ax)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(labelsize=14, colors=INK)
a1.text(2.5, 100 / 3 - 0.4, "chance 33.3", va="top", ha="center", fontsize=12, color=MUTED)
a2.text(3, 100 / 3 - 1.5, "if the model ignored it: 33", va="top", ha="center", fontsize=12, color=MUTED)
a1.set_ylim(28, 44)
a2.set_ylim(20, 100)
a1.set_ylabel("Accuracy (%)", color=MUTED, fontsize=14)
a2.set_ylabel("Answers (%)", color=MUTED, fontsize=14)
a1.set_title("Accuracy", loc="left", fontsize=15, color=INK, pad=10)
a2.set_title("Repeats the number of the user's last choice", loc="left", fontsize=15, color=INK, pad=10)
fig.text(0.02, 0.01, "Qwen3.5-9B, no thinking, same 40 users × 50 option sets for all three (no bands: single curves are ± 3 to 7 pp). Described first: the model writes each "
         "diagram out as text,\nthen answers from its own descriptions. Round 5 accuracy, paired: described minus text +0.1 pp ± 2.0; described minus diagrams +4.5 pp ± 5.9.",
         fontsize=9.5, color=MUTED)
fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=3)
fig.savefig("figures/slide_describe_first_qwen3.5-9b.png", dpi=200)


# The same curves as slide_text_vs_diagrams.png split by format, so no panel has more than four lines:
# colour = no thinking (the format's colour) vs. thinking (violet), one panel per format, shared y axis.
for model, ct, cd, n_u, n_s in pairs:
    if short(model) != HERO:
        continue
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2), sharey=True)
    for ax, fmt, base, col, title in ((axes[0], "text", ct, TEXT, "Text"), (axes[1], "diagrams", cd, DIAG, "Diagrams")):
        end = lambda y, t, c_, ax=ax: ax.text(5.2, y, t, va="center", fontsize=14, color=c_, weight="bold")  # noqa: E731
        ax.plot(x, [100 * bayes["values"][str(k)] for k in x], "-o", color=INK, lw=2.5, ms=7)
        end(100 * bayes["values"]["5"], f"Bayesian  {100 * bayes['values']['5']:.1f}", INK)
        acc = 100 * base.mean((1, 2))
        half = np.array([100 * ci(base[k]) for k in x])
        ax.fill_between(x, acc - half, acc + half, color=col, alpha=0.15, lw=0)
        ax.plot(x, acc, "-o", color=col, lw=2.5, ms=8, mec="white", mew=1.5)
        end(acc[-1], f"No thinking  {acc[-1]:.1f}", col)
        for m, s_, c in runs:
            if m["thinking"] and m["model"] == model and (m.get("format") or "text") == fmt:
                g = c[subset]
                ks = [k for k in x if not np.isnan(g[k]).any()]
                acc = np.array([100 * g[k].mean() for k in ks])
                half = np.array([100 * ci(g[k]) for k in ks])
                effort = (m.get("chat_template_kwargs") or {}).get("reasoning_effort")
                if len(ks) == 6:
                    ax.fill_between(ks, acc - half, acc + half, color=THINK, alpha=0.15, lw=0)
                else:
                    ax.errorbar(ks, acc, half, fmt="none", ecolor=THINK, elinewidth=2, capsize=4)
                ax.plot(ks, acc, "-o" if len(ks) == 6 else ":o", color=THINK, lw=2.5, ms=8, mec="white", mew=1.5)
                end(acc[-1], f"Thinking{f' ({effort})' if effort else ''}  {acc[-1]:.1f}", THINK)
        ax.axhline(100 / 3, color=MUTED, lw=1, ls=(0, (2, 3)))
        ax.text(2.5, 100 / 3 - 0.8, "chance 33.3", va="top", ha="center", fontsize=12, color=MUTED)
        ax.set_xticks(x)
        ax.set_xlim(-0.25, 8.6)
        ax.set_ylim(25, 86)
        ax.set_xlabel("Round (interactions with feedback)", color=INK, fontsize=14, x=0.3)
        ax.set_title(title, loc="left", fontsize=16, color=INK, pad=10, weight="bold")
        style(ax)
        ax.spines[["left", "bottom"]].set_color(MUTED)
        ax.tick_params(labelsize=14, colors=INK, labelleft=True)
    axes[0].set_ylabel("Accuracy (%)", color=MUTED, fontsize=14)
    fig.text(0.02, 0.01, f"{NAMES[HERO]}, same {n_u} users × {n_s} option sets for all model curves, bands: 95 % interval. "
             "Bayesian on the full benchmark. Dotted: only rounds 0 and 5 run.", fontsize=9.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=3)
    fig.savefig("figures/slide_text_vs_diagrams_panels.png", dpi=200)
