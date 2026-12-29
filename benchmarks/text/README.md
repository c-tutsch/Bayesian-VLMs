# Bayesian reasoning benchmark

Reproduces the flight recommendation benchmark (Fig. 2) from Qiu et al. 2026, _Bayesian teaching enables probabilistic reasoning in large language models_ (Nat. Commun.), as a reference for testing newer models.

## Setup (cluster)

```bash
conda create -n bayes-bench python=3.11 && conda activate bayes-bench
pip install -r requirements.txt   # vLLM, Linux + CUDA only
```

## What it does

For each of the 624 simulated users in `data/eval/interaction/flight.jsonl`, the model plays 5 rounds of "Which flight is the best option?". After each round it gets feedback based on its own answer (prompt wording follows Supp. Table H3). After 0..5 rounds (`n_obs`), the conversation branches off once for each of the 100 held-out option sets in `data/eval/heldout/flight.json` (Supp. Fig. A1). These branches never go back into the main conversation. Answers are decoded greedily; with `--thinking`, the thought is sampled with the Qwen3.5 model card's settings (`THINK_SAMPLING`) and a fixed seed (greedy thinking tends to loop until the budget runs out). No system prompt is set, so each model uses its chat template's default.

Each run writes one folder, `runs/<date>_<model>[-think][-<tag>]/` (`--tag` to tell runs apart, `--run-dir` to choose the path; an existing run is never overwritten):

| File | Content | In git |
| --- | --- | --- |
| `manifest.json` | everything needed to reproduce the run: model and HF revision, code commit and script hash (`git_dirty` if uncommitted changes), vLLM/torch/transformers versions, chat-template hash, generation and thinking settings, data hashes, GPUs, SLURM job id, start/end time, checksum and server path of the large files. Written at start with `status: running`, set to `complete` at the end (a job killed by the time limit stays `running`) | yes |
| `stats.json` | parse failure rate, thought truncation rate, thought length (tokens: mean, p50, p95, max) and accuracy per `n_obs` | yes |
| `predictions.jsonl.gz` | `{"user", "n_obs", "set", "rec"}` per line, 624 × 6 × 100 = 374,400 lines, the input for the team's `evaluate_predictions` (~1 MB compressed) | yes |
| `slurm.out` | SLURM stdout, copied by `run_flight.sh` when the job ends | yes |
| `predictions.jsonl` | uncompressed predictions | no |
| `raw.jsonl.gz` | every model answer and thought, for checking how answers were parsed (tens to hundreds of MB) | no, stays on the server |
| `slurm.err` | vLLM progress bars | no |

`.gitignore` handles the split, so on the server `git add runs/ && git commit` picks up only the small files. Folders ending in `-test` or `-dry` are ignored completely. `runs/` also holds the backfilled manifests of the runs from before this layout (`"backfilled": true`, with an `unknown` list for what could not be recovered and `evidence` for where each value comes from). After a run, `python make_report.py` (or `uv run make_report.py`) regenerates [RESULTS.md](RESULTS.md) and its figures from `runs/`; commit them together with the run. `plot_results.py` and `plot_sampling.py` read `runs/` and write `figures/`. The old `--out X.jsonl` still works and writes `X.*` files next to each other.

The assistant answer is pre-filled with `The best option is Flight` (the answer format from Supp. Table H3), and the model only completes the number. With `--thinking`, the model first thinks freely up to `--think-budget` tokens; the script then closes the thought (with a short "answer now" nudge if the budget ran out) and pre-fills the same answer format. Unparseable answers get a seeded random flight (counted in the stats). The model's visible answer, with thinking stripped, stays in the history. vLLM prefix caching reuses each user's history across its 100 held-out queries.

## Run

Every run is described by a config file in `configs/` (YAML, one file per model and mode, comments explain the choices). The config name becomes the run folder name, and the config is copied into the run folder and the manifest, so each result says exactly how it was produced.

```bash
# 1. Quick test on an interactive GPU node (3 users, a few minutes); -test folders are not committed
bash run_interactive.sh
conda activate bayes-bench
python run_flight.py --config configs/qwen3.5-9b.yaml --n-users 3 --tag test
# check runs/<date>_qwen3.5-9b-test/stats.json (parse_fail should be ~0) and skim raw.jsonl.gz (zless)

# 2. Full run as a batch job: GPUs and time limit come from the config's slurm: section
python launch.py configs/qwen3.5-9b.yaml            # add --print to only show the sbatch command
# -> runs/<date>_qwen3.5-9b/

# 3. When it's done
python make_report.py && git add runs/ RESULTS.md figures/ && git commit
```

New model or setting: copy the closest config, change it, give it a name that says what it is (`qwen3.8-27b-think-budget16k.yaml`). One-off overrides go after `--` and are recorded in the manifest's `argv`: `python launch.py configs/qwen3.8-27b.yaml -- --n-users 30 --tag pilot`. Unknown keys in a config are an error, so a typo can't silently fall back to a default.

| Config | Purpose |
| --- | --- |
| `qwen2.5-7b.yaml`, `qwen2.5-32b.yaml` | paper reference models, full benchmark (reproduce the runs from Nov 12 and 15) |
| `qwen3.5-9b.yaml` | Qwen3.5-9B without thinking, full benchmark |
| `qwen3.5-9b-think-subset.yaml` | Qwen3.5-9B thinking, 174 × 58 subset, n_obs 0 and 5 (the Nov 27 run) |
| `qwen3.8-27b.yaml` | Qwen3.8-27B without thinking, full benchmark, greedy answer (comparable with all other runs) |
| `qwen3.8-27b-cardsampling.yaml` | the same with the model card's non-thinking sampling for the answer |
| `qwen3.8-27b-think-budgettest.yaml` | thinking token budget test: 32k budget, 30 × 10 subset, n_obs 0 and 5 |
| `gemma4-26b-moe.yaml`, `gemma4-26b-moe-think-budgettest.yaml` | second model family, same two steps |
| `qwen4-35b-moe.yaml` | Qwen4-35B-A3B without thinking, full benchmark, greedy answer; needs vLLM >= 0.36 in its own env (see the config's comments) |

Sampling fields that a config leaves out take vLLM's defaults (temperature 1.0, top_p 1.0, top_k off, min_p 0, no presence or repetition penalty). The model's `generation_config.json` is not applied, because the script always passes explicit sampling parameters, so write every model-card value into the config.

Every config key is one of the options below (dashes become underscores, e.g. `think_budget: 8192`), plus `slurm:` with `gres`, `time`, `mem`, `cpus_per_task`, `partition` for `launch.py`. The same options also work as command-line flags; flags override the config.

| Option            | Meaning                                                                              |
| ----------------- | ------------------------------------------------------------------------------------ |
| `--config`        | YAML config file (see above)                                                         |
| `--model`         | Hugging Face id (default `Qwen/Qwen2.5-7B-Instruct`)                                 |
| `--format`        | How each offer is shown: `text` (default), `ocr`, `diagrams`, `diagrams-noise` (see below) |
| `--cards`         | Folder with the generated PNG cards (default `<repo>/data/generated`)                |
| `--shard`         | `I/N`: only every N-th selected user, for runs split over parallel jobs (see below) |
| `--image-chunk`   | Image prompts sent to vLLM per call (default 32)                                     |
| `--prompt`        | Feedback wording: `paper` (default), `clear`, `clear-details` (see below)            |
| `--tag`, `--run-dir` | Suffix for the run folder name / explicit run folder                              |
| `--n-users`       | Seeded random subset of users (default all 624); subsets fail `evaluate_predictions` |
| `--n-sets`        | Seeded random subset of held-out option sets (default all 100)                       |
| `--eval-n-obs`    | Which n_obs to score, e.g. `0,5` (default all six)                                   |
| `--seed`          | Seed for the subset, thinking samples and parse-failure fallback (default 0)         |
| `--think-greedy`  | Greedy thinking instead of `THINK_SAMPLING`                                          |
| `--thinking`      | Reasoning on (default off)                                                           |
| `--think-budget`  | Token budget for thinking output (default 4096)                                      |
| `--think-sampling` | Sampling for the thought, replacing `THINK_SAMPLING` (Qwen3.5 card); a mapping in YAML, a JSON dict as a flag |
| `--chat-template-kwargs` | Extra chat template variables, e.g. `{"reasoning_effort": "low"}` for Qwen4; a mapping in YAML, a JSON dict as a flag |
| `--answer-sampling` | Sampling for the flight number after the pre-fill (default greedy, as in the paper); a mapping in YAML, a JSON dict as a flag |
| `--note`          | Free-text purpose of the run, stored in the manifest                                 |
| `--max-model-len` | vLLM context length (default 16384), raise if raising thinking budget                |
| `--tp`            | Tensor-parallel GPUs, e.g. `--tp 2` with `sbatch --gres=gpu:2`                       |
| `--trust-remote-code` | Let vLLM run code from the model repository, for models that require it (Qwen4)  |
| `--dry-run`       | Fake model, no GPU: checks only the pipeline and output format                       |

### Image formats

`--format` replaces the text of every offer (history and held-out) by its PNG card and leaves the rest of the conversation unchanged, so a model's text and image runs differ only in how the three flights are shown. `ocr` is the original text rendered as an image, `diagrams` shows the four features as charts, `diagrams-noise` adds unrelated notices and a distractor chart. One run covers one format; the format is part of the run folder name and of the manifest. Thinking is not supported with images.

```bash
# once per checkout, in the repository root (Pillow is installed with vLLM); writes data/generated/{ocr,diagrams,diagrams-noise}/
python generate_ocr_cards.py && python generate_diagram_cards.py

# in benchmarks/text
python run_flight.py --config configs/gemma4-12b.yaml --format diagrams --n-users 3 --tag test   # quick test
python launch.py configs/gemma4-12b.yaml -- --format diagrams                                  # -> runs/<date>_gemma4-12b-diagrams/
```

The conversations are identical to those of the earlier visual runner (`benchmarks/visual/run_flight_ada.py`), whose full Qwen3.5-9B results in `benchmarks/visual/results/ada-qwen35-9b-bf16/` are the reference for a new setup: a Qwen3.5-9B run here should land within about 0.1 pp of them. Image prompts are much longer than text ones (about 950 tokens per card for Qwen3.5, so about 5,700 at n_obs=5), so expect clearly longer runtimes than for text and check that `max_model_len` fits.

### Splitting a run over parallel jobs

A full image run (624 users x 100 sets x 6 rounds, up to six cards per prompt) takes tens of GPU hours, far more than one job's time limit, and a job cannot be resumed. `--shards N` submits one Slurm array job with N tasks (`<jobid>_0` ... `<jobid>_N-1`), each running one shard of the users on its own GPUs; each writes its own run folder, and `merge_shards.py` joins them into one run with one manifest and one `stats.json`. The merged result is identical to an unsplit run for greedy decoding; sampled runs use a separate seed range per shard.

```bash
python launch.py configs/gemma4-12b.yaml --shards 20 -- --format diagrams   # 1 array job, 20 tasks -> runs/<date>_gemma4-12b-diagrams-shardIIof20/
python merge_shards.py runs/<date>_gemma4-12b-diagrams-shard*of20           # when all are done -> runs/<date>_gemma4-12b-diagrams/
```

The merge refuses incomplete or inconsistent sets of shards, so a failed shard has to be rerun first (`python launch.py ... --shards 20 --array 7` resubmits only task 7). Shard folders are git-ignored; commit the merged folder. Its manifest lists the parts (`merged_from`) and the summed `gpu_hours`.

### Prompt variants

In the paper's wording the feedback on one offer opens the message that contains the next offer: `Your option Flight 1 is incorrect. I prefer Flight 2.` followed by `Which flight is the best option?` and three new flights. "Flight 2" can then be read as a flight of the new offer. `--prompt` selects the wording; the variant is part of the run folder name and of the manifest.

| `--prompt` | Question | Feedback | Formats |
| --- | --- | --- | --- |
| `paper` (default) | `Which flight is the best option?` | `Your option Flight 1 is incorrect. I prefer Flight 2.` | all |
| `clear` | `Trip 3: Which flight is the best option?` | `Feedback on trip 2: your option Flight 1 was incorrect. I preferred Flight 2 of trip 2.` | all, same words for text and images |
| `clear-details` | as `clear` | as `clear`, plus the chosen flight's features: `... Flight 2 of trip 2 (departure time: 02:00 PM, ...).` | text only |

`clear` only removes the ambiguity. `clear-details` also restates the evidence, so a gain over `clear` is not due to the ambiguity; it is the wording of the 40-user pilot (`fix-a`, text) and exists to separate the two effects.

```bash
python launch.py configs/gemma4-12b.yaml -- --prompt clear                      # -> runs/<date>_gemma4-12b-clear/
python launch.py configs/gemma4-12b.yaml -- --format diagrams --prompt clear    # -> runs/<date>_gemma4-12b-diagrams-clear/
```

### Thinking runs on a subset

A full thinking run takes about a week on one L40S. `plot_sampling.py` (uses the full non-thinking results; `uv run plot_sampling.py`, or `pip install matplotlib` in the conda env and `python plot_sampling.py`) shows how far a subset lands from the full result: about 3 users per option set is the most efficient. Recommended:

```bash
python launch.py configs/qwen3.5-9b-think-subset.yaml
```

Expected runtime (from a 30-user pilot: thoughts average ~4,200 tokens, 0.3 % hit the 8192 budget, ~2.7 s per prompt): n_obs=0 2,900 prompts ≈ 2 h, 5 interaction rounds ≈ 40 min, n_obs=5 10,092 prompts ≈ 8 h, so ≈ 11 h. Stats are written after n_obs=0, so the cutoff rate can be checked after ~2.5 h.

Expected 95 % error vs. the full 624 × 100 run: accuracy ±0.022, gain (n_obs 0 → 5) ±0.016, difference to another run on the same subset ±0.015. The subset is stored in `stats.json` (`users`, `sets`).

One L40S (48 GB) fits models up to about 20B parameters in bf16. Qwen2.5-32B needs `--tp 2`.

Paper reference (seed 0 data): Qwen2.5-7B 37 → 37 % (`n_obs` 1 → 5), Bayesian Assistant ≈ 57 → 80 %.
