# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "matplotlib"]
# ///
"""Regenerate RESULTS.md and its figures from runs/*/manifest.json + stats.json. Run after every new run:

  uv run make_report.py      # or: python make_report.py (needs numpy + matplotlib), from benchmarks/text

Writes figures/accuracy.png (our runs vs. the paper and the Bayesian Assistant, references/flight.json),
figures/results.png (via plot_results.py, with subset error bars), figures/gain.png, figures/thinking.png and RESULTS.md.
Runs are included if their manifest status is "complete" or "partial" and they are not dry runs.
Never edit RESULTS.md by hand: edit a run's manifest "note" or this script instead.
"""

import datetime
import gzip
import json
import runpy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

FIG = Path("figures")
# Categorical slots in fixed order (validated palette); a model keeps its colour, thinking runs reuse it dashed.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#8f6bd8", "#d84b4b"]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
PAPER = (
    "Paper reference (Qiu et al. 2026, Fig. 2, seed 0 data): Qwen2.5-7B 37 % → 37 % (n_obs 1 → 5), "
    "Bayesian Assistant ≈ 57 % → 80 %."
)

held = json.load(open("data/eval/heldout/flight.json"))
labels = np.array([u["idxs"] for u in held["user_idxs"]])
U, S = labels.shape


def load_runs():
    runs = []
    for p in sorted(Path("runs").glob("*/manifest.json")):
        m = json.load(open(p))
        if m.get("status") not in ("complete", "partial") or m.get("dry_run"):
            continue
        m["dir"] = p.parent
        m["stats"] = json.load(open(p.parent / "stats.json"))
        m["format"] = m.get("format") or "text"  # runs from before --format existed are text runs
        m["prompt"] = m.get("prompt") or "paper"  # likewise for --prompt
        m["variant"] = ", ".join(v for v, default in ((m["format"], "text"), (m["prompt"], "paper")) if v != default)
        m["label"] = (m["model"].split("/")[-1] + (" thinking" if m["thinking"] else "")
                      + (f" [{m['variant']}]" if m["variant"] else ""))
        # the runner always stores the user and set ids, so a subset is one with fewer than all of them
        m["subset"] = len(m["stats"].get("users", range(U))) < U or len(m["stats"].get("sets", range(S))) < S
        runs.append(m)
    return runs


def predictions_path(d):
    for name in ("predictions.jsonl", "predictions.jsonl.gz"):
        if (d / name).exists():
            return d / name
    return None


def correct_matrix(path):
    """(6, U, S) 0/1 correctness; -1 where the run has no prediction."""
    c = np.full((6, U, S), -1, dtype=np.int8)
    fh = gzip.open(path, "rt") if path.suffix == ".gz" else open(path)
    for line in fh:
        d = json.loads(line)
        c[d["n_obs"], d["user"], d["set"]] = d["rec"] == labels[d["user"], d["set"]]
    return c


def acc(run, k):
    e = run["stats"]["eval"].get(str(k))
    return None if e is None else e["accuracy"]


def fmt(x, pct=True):
    if x is None:
        return "–"
    return f"{100 * x:.1f}" if pct else str(x)


def wall_hours(m):
    try:
        a = datetime.datetime.fromisoformat(m["start"])
        b = datetime.datetime.fromisoformat(m["end"])
        return (b - a).total_seconds() / 3600
    except (TypeError, ValueError):
        return None


def spread(items, gap):
    """items: [(y, ...)] at one x -> same items with y pushed apart to at least `gap`, keeping their order."""
    items = sorted(items, key=lambda t: t[0])
    out, last = [], None
    for it in items:
        y = it[0] if last is None else max(it[0], last + gap)
        out.append((y,) + tuple(it[1:]))
        last = y
    return out


def accuracy_figure(runs, colors, ref):
    """The team's standard plot: accuracy per round, our runs (solid, labelled) vs. the paper (dashed squares,
    same colour), plus the Bayesian Assistant as the upper bound of what is statistically possible."""
    fig, ax = plt.subplots(figsize=(10, 6.2))
    labels = {}  # x -> [(y, text, colour)]
    ba = ref["bayesian_assistant"]
    xs = sorted(int(k) for k in ba["values"])
    ys = [100 * ba["values"][str(k)] for k in xs]
    ax.plot(xs, ys, "-", color=INK, lw=2, marker="o", ms=8, label=f"{ba['label']} (Bayesian upper bound)")
    for x, y in zip(xs, ys):
        labels.setdefault(x, []).append((y, f"{y:.1f}", INK))
    paper = ref.get("paper", {})
    pb = paper.get("bayesian_assistant")
    if pb:
        ks = sorted(int(k) for k in pb)
        ax.plot(ks, [100 * pb[str(k)] for k in ks], "--", color=INK, lw=1.5, marker="s", ms=9, mfc="none",
                mew=1.5, label=f"{ba['label']} (paper)")
    for r in runs:
        st, col = r["stats"], colors[r["model"]]
        ks = sorted(int(k) for k in st["eval"])
        ys = [100 * st["eval"][str(k)]["accuracy"] for k in ks]
        name = r["model"].split("/")[-1].removesuffix("-Instruct")
        tag = "ours" + (f", {r['variant']}" if r["variant"] else "") + (", thinking" if r["thinking"] else "") + (
            f", {len(st['users'])}×{len(st['sets'])} subset" if r["subset"] else "")
        # a subset run measured only some rounds: dotted, so the line doesn't look like measured points
        ls = ":" if r["subset"] else "-"
        ax.plot(ks, ys, ls, color=col, lw=2, marker="D" if r["thinking"] else "o", ms=8,
                mec="white" if r["thinking"] else col, mew=1.5, label=f"{name} ({tag})")
        for x, y in zip(ks, ys):
            labels.setdefault(x, []).append((y, f"{y:.1f}", col))
    seen = set()
    for r in runs:
        pv = paper.get(r["model"])
        if not pv or r["model"] in seen:
            continue
        seen.add(r["model"])
        ks = sorted(int(k) for k in pv)
        ax.plot(ks, [100 * pv[str(k)] for k in ks], "--", color=colors[r["model"]], lw=1.5, marker="s", ms=9,
                mfc="none", mew=1.5, label=f"{r['model'].split('/')[-1].removesuffix('-Instruct')} (paper)")
    ax.axhline(100 / 3, ls=":", color=MUTED, lw=1)
    ax.text(2.5, 100 / 3 - 0.4, "chance (33.3)", va="top", ha="center", fontsize=8, color=MUTED)
    lo, hi = ax.get_ylim()
    gap = 0.028 * (hi - lo)
    for x, items in labels.items():
        if x == 0:  # round 0: all runs sit near chance, so the labels go to the left in a column
            for y, text, col in spread(items, gap):
                ax.annotate(text, (x, y), textcoords="offset points", xytext=(-10, 0), ha="right",
                            va="center", fontsize=7.5, color=col)
        else:  # later rounds: above the point, pushed apart where values are close
            for (y, text, col), (y0, *_) in zip(spread(items, gap), sorted(items, key=lambda t: t[0])):
                ax.annotate(text, (x, y0), xytext=(x, y + 0.9 * gap), textcoords="data", ha="center",
                            va="bottom", fontsize=7.5, color=col,
                            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.85})
    ax.set_xticks(range(6))
    ax.set_xlim(-0.6, 5.6)
    ax.set_xlabel("Round (interactions with feedback before the held-out queries)", color=INK)
    ax.set_ylabel("Accuracy (%)", color=INK)
    ax.set_title("4-feature flight task: accuracy per round, our runs vs. paper", loc="left", color=INK, fontsize=11)
    ax.legend(fontsize=8, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "accuracy.png", dpi=150)
    plt.close(fig)
    return "accuracy.png"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def gain_figure(runs, colors, full_c):
    """Gain acc(n_obs=5) - acc(n_obs=0) per run; subset runs also get their non-thinking model on the same subset."""
    rows = []
    for r in runs:
        a0, a5 = acc(r, 0), acc(r, 5)
        if a0 is None or a5 is None:
            continue
        scope = f"{len(r['stats']['users'])}×{len(r['stats']['sets'])} subset" if r["subset"] else "full"
        rows.append((f"{r['label']} ({scope})", a5 - a0, colors[r["model"]], r["thinking"]))
        base = r["model"].split("/")[-1]
        if r["subset"] and base in full_c:
            c = full_c[base][[0, 5]][:, r["stats"]["users"]][:, :, r["stats"]["sets"]].mean((1, 2))
            rows.append((f"{base} (same subset)", c[1] - c[0], colors[r["model"]], False))
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(rows) + 1.2))
    y = np.arange(len(rows))[::-1]
    for yi, (name, g, col, think) in zip(y, rows):
        g = 100 * g
        ax.barh(yi, g, height=0.6, color=col, hatch="//" if think else None, edgecolor="white", lw=0)
        ax.text(g + 0.3 if g >= 0 else g - 0.3, yi, f"{g:+.1f} pp", va="center",
                ha="left" if g >= 0 else "right", fontsize=8, color=INK)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=8)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("accuracy gain from n_obs = 0 to n_obs = 5 [percentage points]  (hatched: thinking)", color=INK)
    ax.set_title("Belief updating: how much feedback helps", loc="left", color=INK, fontsize=11)
    style(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "gain.png", dpi=150)
    plt.close(fig)
    return "gain.png"


def thinking_figure(runs, colors):
    """Truncation rate (and thought length, once logged) against conversation length, for thinking runs."""
    think = [r for r in runs if r["thinking"]]
    if not think:
        return None
    has_len = any(v.get("think_tokens") for r in think for v in r["stats"]["eval"].values())
    fig, axes = plt.subplots(1, 2 if has_len else 1, figsize=(11 if has_len else 7, 4), squeeze=False)
    ax = axes[0, 0]
    for r in think:
        st, col = r["stats"], colors[r["model"]]
        rounds = sorted(int(k) for k in st["interaction"])
        ax.plot(rounds, [st["interaction"][str(k)]["think_truncated"] for k in rounds], "-", color=col, lw=2,
                marker="o", ms=8, label=f"{r['label']} interaction rounds (budget {r['think_budget']})")
        ks = sorted(int(k) for k in st["eval"])
        ax.plot(ks, [st["eval"][str(k)]["think_truncated"] for k in ks], "D", color=col, ms=9, mec="white", mew=2,
                label=f"{r['label']} held-out queries")
    ax.set_xlabel("interaction rounds already in the conversation", color=INK)
    ax.set_ylabel("share of thoughts cut off by the budget", color=INK)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("Thinking runs: budget cut-offs grow with context", loc="left", color=INK, fontsize=11)
    ax.legend(fontsize=8, frameon=False)
    style(ax)
    if has_len:
        ax = axes[0, 1]
        for r in think:
            st, col = r["stats"], colors[r["model"]]
            ks = sorted(int(k) for k in st["eval"] if st["eval"][k].get("think_tokens"))
            if not ks:
                continue
            p50 = [st["eval"][str(k)]["think_tokens"]["p50"] for k in ks]
            p95 = [st["eval"][str(k)]["think_tokens"]["p95"] for k in ks]
            ax.plot(ks, p50, "-o", color=col, lw=2, ms=8, label=f"{r['label']} median")
            ax.plot(ks, p95, "--o", color=col, lw=2, ms=8, mfc="white", label=f"{r['label']} p95")
            ax.axhline(r["think_budget"], color=MUTED, lw=0.8, ls=":")
        ax.set_xlabel("n_obs", color=INK)
        ax.set_ylabel("thought length [tokens]", color=INK)
        ax.set_title("Thought length on held-out queries", loc="left", color=INK, fontsize=11)
        ax.legend(fontsize=8, frameon=False)
        style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "thinking.png", dpi=150)
    plt.close(fig)
    return "thinking.png"


def scope(r):
    st = r["stats"]
    n_obs = ",".join(sorted(st["eval"], key=int))
    if r["subset"]:
        return f"{len(st['users'])} users × {len(st['sets'])} sets, n_obs {n_obs}"
    return f"full (624 × 100), n_obs {n_obs}"


def run_table(runs):
    head = ("| Run | Thinking | Scope | acc n_obs=0 | acc n_obs=5 | Gain (pp) | Cut off at n_obs=5 | GPUs | Wall time | Code |\n"
            "|---|---|---|---|---|---|---|---|---|---|\n")
    lines = []
    for r in runs:
        a0, a5 = acc(r, 0), acc(r, 5)
        gain = f"{100 * (a5 - a0):+.1f}" if a0 is not None and a5 is not None else "–"
        e5 = r["stats"]["eval"].get("5", {})
        cut = f"{e5['think_truncated']:.0%}" if r["thinking"] and "think_truncated" in e5 else "–"
        think = f"on, budget {r['think_budget']}" if r["thinking"] else "off"
        gpus = r.get("hardware", {}).get("gpus")
        gpus = f"{len(gpus)}× {gpus[0].removeprefix('NVIDIA ')}" if gpus else "?"
        h = wall_hours(r)
        wall = f"{h:.1f} h" if h else "?"
        code = (r.get("reference_commit") or "?")[:7] + (" (dirty)" if r.get("git_dirty") else "")
        status = "" if r["status"] == "complete" else f" ({r['status']})"
        lines.append(f"| [{r['dir'].name}](runs/{r['dir'].name}/manifest.json){status} | {think} | {scope(r)} | "
                     f"{fmt(a0)} | {fmt(a5)} | {gain} | {cut} | {gpus} | {wall} | `{code}` |")
    return head + "\n".join(lines) + "\n"


def curve_table(runs, ref):
    head = "| Run | " + " | ".join(f"n_obs={k}" for k in range(6)) + " |\n|---|" + "---|" * 6 + "\n"
    rows = [f"| {r['label']}{' (subset)' if r['subset'] else ''} | " + " | ".join(fmt(acc(r, k)) for k in range(6)) + " |"
            for r in runs]
    ba = ref["bayesian_assistant"]
    rows.append(f"| {ba['label']} (upper bound) | " + " | ".join(fmt(ba["values"].get(str(k))) for k in range(6)) + " |")
    for model, pv in ref.get("paper", {}).items():
        if model.startswith("_"):
            continue
        name = ba["label"] if model == "bayesian_assistant" else model.split("/")[-1]
        rows.append(f"| {name} (paper, approx.) | " + " | ".join(fmt(pv.get(str(k))) for k in range(6)) + " |")
    return head + "\n".join(rows) + "\n"


def run_notes(runs):
    out = []
    for r in runs:
        st = r["stats"]
        lines = [f"### {r['dir'].name}", ""]
        lines.append(f"- **Model:** `{r['model']}`" + (f", revision `{r['revision']}`" if r.get("revision") else ""))
        gen = "greedy answer after the pre-fill `The best option is Flight`"
        if r["thinking"]:
            gen = (f"thinking up to {r['think_budget']} tokens, sampled with {r.get('think_sampling')}, "
                   f"{r.get('samples_per_prompt')} samples per distinct n_obs=0 prompt; then " + gen)
        lines.append(f"- **Generation:** {gen}; context {r.get('context')}, seed {r.get('seed')}")
        v = r.get("versions") or {}
        lines.append(f"- **Code / engine:** commit `{r.get('reference_commit')}`, vLLM {v.get('vllm') or '?'}, "
                     f"tensor parallel {r.get('tensor_parallel_size')}")
        if r.get("note"):
            lines.append(f"- **Note:** {r['note']}")
        pf = max((e.get("parse_fail", 0) for e in st["eval"].values()), default=0)
        if pf:
            lines.append(f"- **Parse failures:** up to {pf:.1%} (scored as a random flight)")
        if r.get("backfilled"):
            lines.append("- **Backfilled** from logs and git history after the run. Not recoverable: "
                         + "; ".join(r.get("unknown") or ["nothing"]))
        missing = [k for k, f in (r.get("files") or {}).items() if not f.get("path")]
        if missing:
            lines.append(f"- **Missing files:** {', '.join(missing)}")
        out.append("\n".join(lines))
    return "\n\n".join(out) + "\n"


def main():
    FIG.mkdir(exist_ok=True)
    runs = load_runs()
    runs.sort(key=lambda r: r["dir"].name)  # by date
    models = list(dict.fromkeys(r["model"] for r in runs))
    colors = {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(models)}
    full_c = {}
    for r in runs:
        p = predictions_path(r["dir"])
        if p and not r["subset"] and not r["thinking"] and not r["variant"]:
            full_c[r["model"].split("/")[-1]] = correct_matrix(p)

    ref = json.load(open("references/flight.json"))
    accuracy = accuracy_figure(runs, colors, ref)
    runpy.run_path("plot_results.py", run_name="__main__")  # figures/results.png, with subset error bars
    gain = gain_figure(runs, colors, full_c)
    think = thinking_figure(runs, colors)

    md = [
        "# Flight benchmark results (text)",
        "",
        "<!-- Generated by make_report.py from runs/*/manifest.json. Do not edit by hand; rerun the script. -->",
        "",
        f"Last generated {datetime.date.today().isoformat()} from {len(runs)} runs. Setup: Qiu et al. 2026 Fig. 2 "
        "(624 simulated users, 5 interaction rounds with feedback, 100 held-out option sets per n_obs); "
        "accuracy = share of held-out queries where the model picks the user's preferred flight. Chance is 33.3 %. "
        "How the benchmark works and how to run it: [README.md](README.md).",
        "",
        "## Runs",
        "",
        run_table(runs),
        "Accuracy in %. Subset runs carry sampling error (about ±2 pp at 174 × 58, see the figure below); "
        "full runs have none. Click a run for its full manifest.",
        "",
        "## Accuracy per round vs. paper",
        "",
        f"![Accuracy per round](figures/{accuracy})",
        "",
        "Solid: our runs. Dashed squares: values read from the paper's figures (approximate, ±1–2 pp). Black: "
        "the Bayesian Assistant, the upper bound of what a learner can reach from the same feedback, computed on our "
        "data with the team's reference module; see [references/flight.json](references/flight.json) for sources.",
        "",
        curve_table(runs, ref),
        "## Accuracy with subset error bars",
        "",
        "![Accuracy vs n_obs](figures/results.png)",
        "",
    ]
    if gain:
        md += ["## Belief updating (gain from feedback)", "", f"![Gain](figures/{gain})", "",
               "Gain = accuracy at n_obs = 5 minus accuracy at n_obs = 0. For a subset run, the bar below it is the "
               "non-thinking model scored on exactly the same users and sets, which is the fair comparison.", ""]
    if think:
        md += ["## Thinking cost", "", f"![Thinking](figures/{think})", "",
               "A thought that reaches the budget is closed by the script with an \"answer now\" nudge, so a high "
               "cut-off rate means the result reflects budget forcing, not unconstrained reasoning. Thought lengths "
               "are logged for runs made with the manifest-writing version of run_flight.py.", ""]
    md += [ "## Run details", "", run_notes(runs),
           "## Subset sizes", "", "![Sampling](figures/sampling.png)", "",
           "How far a seeded random subset of users × option sets lands from the full result, from the full "
           "non-thinking runs (`plot_sampling.py`).", ""]
    Path("RESULTS.md").write_text("\n".join(md))
    print("wrote RESULTS.md")


if __name__ == "__main__":
    main()
