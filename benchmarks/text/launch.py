"""Submit a benchmark config to SLURM with the resources from its `slurm:` section.

  python launch.py configs/qwen3.8-27b.yaml                 # sbatch ... run_flight.sh --config configs/qwen3.8-27b.yaml
  python launch.py configs/qwen3.8-27b.yaml --print         # only show the sbatch command
  python launch.py configs/qwen3.8-27b.yaml -- --n-users 30 # everything after -- goes to run_flight.py (overrides)
  python launch.py configs/gemma4-12b.yaml --shards 20 -- --format diagrams  # one Slurm array job with 20 tasks, one
                                                            # per shard of users; join them with merge_shards.py
  python launch.py configs/gemma4-12b.yaml --shards 20 --array 7 -- --format diagrams  # rerun only task 7

The run lands in runs/<date>_<config name>/ and keeps a copy of the config; see README.md.
"""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

# sbatch option for each key of the config's slurm section; defaults are those in run_flight.sh
SBATCH = {"partition": "--partition", "gres": "--gres", "cpus_per_task": "--cpus-per-task", "mem": "--mem",
          "time": "--time"}

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--print", action="store_true", help="show the command, don't submit")
ap.add_argument("--time", help="time limit for this submission, overriding the config, e.g. 03:00:00")
ap.add_argument("--shards", type=int, default=1, help="split the users over this many tasks of one Slurm array job")
ap.add_argument("--array", help="with --shards: which tasks to submit (default all), e.g. 7 or 3,7 to rerun failed ones")
argv = sys.argv[1:]
cut = argv.index("--") if "--" in argv else len(argv)
a, extra = ap.parse_args(argv[:cut]), argv[cut + 1 :]  # after --: flags passed on to run_flight.py

cfg = yaml.safe_load(Path(a.config).read_text()) or {}
slurm = cfg.get("slurm") or {}
unknown = set(slurm) - set(SBATCH)
if unknown:
    raise SystemExit(f"{a.config}: unknown slurm keys {sorted(unknown)}; valid: {sorted(SBATCH)}")
cmd = ["sbatch", f"--job-name=flight-{Path(a.config).stem}"]
if a.time:
    slurm["time"] = a.time
cmd += [f"{SBATCH[k]}={v}" for k, v in slurm.items()]
if a.shards > 1:
    # One Slurm array job: task I runs shard I of N (run_flight.sh adds --shard from the task id).
    cmd += [f"--array={a.array or f'0-{a.shards - 1}'}", f"--export=ALL,BENCH_SHARDS={a.shards}"]
cmd += ["run_flight.sh", "--config", a.config, *extra]
print(shlex.join(cmd))
if not a.print:
    Path("slurm_logs").mkdir(exist_ok=True)
    subprocess.run(cmd, check=True)
