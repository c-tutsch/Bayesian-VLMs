"""Join the run folders of a run that was split with --shard I/N (launch.py --shards N) into one run folder.

  python merge_shards.py runs/2026-12-11_gemma4-12b-diagrams-shard*of20
  -> runs/2026-12-11_gemma4-12b-diagrams/  (the shard folders' common name; --out picks another)

Run it on the server, where each shard's raw.jsonl.gz still is: accuracy, parse failures and thought lengths are
recomputed from the shards' predictions and raw answers, not averaged from their stats. Refuses to merge unless the
complete shard folders hold every user exactly once and were made with the same settings. Leftover folders of failed
or repeated tasks may be in the list: per shard the most recent complete folder is used. A failed shard may be rerun
in finer pieces (shard 3 of 8 as shards 3 and 11 of 16). The shard folders stay as they are.
"""

import argparse
import datetime
import gzip
import json
import math
import re
import shutil
from pathlib import Path

from run_flight import file_record, gzip_file, length_summary

# Manifest fields that may differ between shards of one run.
PER_SHARD = {"argv", "shard", "run_id", "status", "start", "end", "hardware", "files", "outcome", "n_users"}

ap = argparse.ArgumentParser()
ap.add_argument("shards", nargs="+", type=Path)
ap.add_argument("--out", type=Path)
ap.add_argument("--heldout", default="data/eval/heldout/flight.json")
a = ap.parse_args()

found = [(json.loads((d / "manifest.json").read_text()), d) for d in a.shards if (d / "manifest.json").exists()]
# A wildcard also matches leftovers of failed or repeated tasks (folders ending in -2, -3, ...). Per shard, keep
# the complete folder, the most recent one if a shard completed more than once, and say what was skipped.
best = {}
for m, d in sorted(found, key=lambda r: r[0]["start"]):
    key = tuple(m["shard"])
    if m["status"] != "complete":
        print(f"skipping {d} ({m['status']})")
        continue
    if key in best:
        print(f"skipping {best[key][1]} (repeated), using {d}")
    best[key] = (m, d)
runs = [best[k] for k in sorted(best)]
if not runs:
    raise SystemExit("no complete shard folder")
first = runs[0][0]
# Shard I/N holds every N-th user from the I-th on, so a failed shard may be rerun in finer pieces (3/8 as 3/16 and
# 11/16). Together the folders must hold every position exactly once.
period = math.lcm(*(n for _, n in best))
cover = [sum(r % n == i for i, n in best) for r in range(period)]
if set(cover) != {1}:
    raise SystemExit(
        f"shards {sorted(best)} do not cover every user exactly once: "
        f"positions (mod {period}) missing {[r for r, c in enumerate(cover) if c == 0]}, "
        f"doubled {[r for r, c in enumerate(cover) if c > 1]}"
    )
for m, d in runs:
    diff = sorted(k for k in set(m) | set(first) if k not in PER_SHARD and m.get(k) != first.get(k))
    # A shard rerun after an unrelated commit is fine as long as the runner itself is byte-identical.
    if m["runner_sha256"] == first["runner_sha256"]:
        diff = [k for k in diff if k != "reference_commit"]
    if diff:
        raise SystemExit(f"{d} differs from {runs[0][1]} in {diff}")

out = a.out or runs[0][1].with_name(re.sub(r"-shard\d+of\d+(-\d+)?$", "", runs[0][1].name))
if (out / "manifest.json").exists():
    raise SystemExit(f"{out} already holds a run")
out.mkdir(parents=True, exist_ok=True)

held = json.load(open(a.heldout))
stats = json.loads((runs[0][1] / "stats.json").read_text())
stats["users"] = sorted(u for _, d in runs for u in json.loads((d / "stats.json").read_text())["users"])
assert len(set(stats["users"])) == len(stats["users"]), "a user is in two shards"

# predictions.jsonl: the shards' lines in user order (rec already holds the random fallback for parse failures).
preds = sorted(
    (json.loads(line) for _, d in runs for line in gzip.open(d / "predictions.jsonl.gz", "rt")),
    key=lambda r: (r["n_obs"], r["user"], r["set"]),
)
assert len(preds) == len(stats["users"]) * len(stats["sets"]) * len(first["n_obs"]), "missing or duplicate predictions"
with open(out / "predictions.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in preds)

# raw.jsonl: concatenated; parse failures, cut-offs and thought lengths per round come from here.
groups = {}
with open(out / "raw.jsonl", "w") as f:
    for _, d in runs:
        for line in gzip.open(d / "raw.jsonl.gz", "rt"):
            f.write(line)
            r = json.loads(line)
            key = ("eval", r["n_obs"]) if r["kind"] == "eval" else ("interaction", r["round"])
            groups.setdefault(key, []).append(r)
correct = {}
for r in preds:
    correct.setdefault(r["n_obs"], []).append(r["rec"] == held["user_idxs"][r["user"]]["idxs"][r["set"]])
stats["eval"], stats["interaction"] = {}, {}
for (kind, k), rs in sorted(groups.items()):
    stats[kind][str(k)] = {
        "parse_fail": sum(r["rec"] is None for r in rs) / len(rs),
        "think_truncated": sum(r["think_truncated"] for r in rs) / len(rs),
        "think_tokens": length_summary([r["think_tokens"] for r in rs]),
        **({"accuracy": sum(correct[k]) / len(correct[k])} if kind == "eval" else {}),
    }
(out / "stats.json").write_text(json.dumps(stats, indent=2))



def hours(m):
    return (datetime.datetime.fromisoformat(m["end"]) - datetime.datetime.fromisoformat(m["start"])).total_seconds() / 3600


manifest = {k: v for k, v in first.items() if k not in PER_SHARD}
manifest |= {
    "status": "complete",
    "run_id": out.name,
    "shard": None,
    "merged_from": [m["run_id"] for m, _ in runs],
    "reference_commits": sorted({m["reference_commit"] for m, _ in runs}),  # more than one: see runner_sha256
    "n_users": len(stats["users"]),
    "start": min(m["start"] for m, _ in runs),
    "end": max(m["end"] for m, _ in runs),
    "gpu_hours": round(sum(hours(m) * max(1, len(m["hardware"]["gpus"] or [])) for m, _ in runs), 2),
    "hardware": first["hardware"] | {"host": sorted({m["hardware"]["host"] for m, _ in runs}), "slurm_job_id": [m["hardware"]["slurm_job_id"] for m, _ in runs]},
    "argv": first["argv"],
    "outcome": {"eval": stats["eval"], "interaction": stats["interaction"]},
    "files": {"predictions": file_record(gzip_file(out / "predictions.jsonl")),
              "raw": file_record(gzip_file(out / "raw.jsonl", remove=True))},
}
(out / "manifest.json").write_text(json.dumps(manifest, indent=2))
if (runs[0][1] / "config.yaml").exists():
    shutil.copyfile(runs[0][1] / "config.yaml", out / "config.yaml")
print(f"merged {len(runs)} shards, {len(stats['users'])} users -> {out}")
for k, e in stats["eval"].items():
    print(f"n_obs={k}", e)
