"""Submit a benchmark config to SLURM with the resources from its `slurm:` section.

  python launch.py configs/qwen3.8-27b.yaml                 # sbatch ... run_flight.sh --config configs/qwen3.8-27b.yaml
  python launch.py configs/qwen3.8-27b.yaml --print         # only show the sbatch command
  python launch.py configs/qwen3.8-27b.yaml -- --n-users 30 # everything after -- goes to run_flight.py (overrides)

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
argv = sys.argv[1:]
cut = argv.index("--") if "--" in argv else len(argv)
a, extra = ap.parse_args(argv[:cut]), argv[cut + 1 :]  # after --: flags passed on to run_flight.py

cfg = yaml.safe_load(Path(a.config).read_text()) or {}
slurm = cfg.get("slurm") or {}
unknown = set(slurm) - set(SBATCH)
if unknown:
    raise SystemExit(f"{a.config}: unknown slurm keys {sorted(unknown)}; valid: {sorted(SBATCH)}")
cmd = ["sbatch", f"--job-name=flight-{Path(a.config).stem}"]
cmd += [f"{SBATCH[k]}={v}" for k, v in slurm.items()]
cmd += ["run_flight.sh", "--config", a.config, *extra]
print(shlex.join(cmd))
if not a.print:
    Path("slurm_logs").mkdir(exist_ok=True)
    subprocess.run(cmd, check=True)
