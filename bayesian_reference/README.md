# Bayesian Assistant — Reference Module

## What this is

A NumPy reimplementation of the Bayesian Assistant and its evaluation metrics for the flight recommendation task in Qiu et al., "Bayesian teaching enables probabilistic reasoning in large language models" (Nature Communications 2026).
It is the ground-truth reference for LLM/VLM evaluations: a model run writes a predictions file, and this module scores it.
It contains no model code.

## Setup
Run all commands from this folder (bayesian_reference/).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
```

Download the data from Zenodo (<https://zenodo.org/records/17677329>) and unzip it to `./data`. The `data/` folder is gitignored. Tests that need the data are skipped if it is missing. (but scripts need the data)

## Quick start

```bash
pytest -q
python scripts/run_reference.py
python scripts/evaluate_file.py PREDICTIONS.jsonl --users 0-49 --n-obs 1,5 --sets 0-99 --name MODEL
```

`run_reference.py` writes the Bayesian and oracle reference curves to `outputs/`. `evaluate_file.py` prints success, agreement with the Bayesian assistant and the fail rate for each `n_obs`, next to the reference values on the same subset.

## Predictions format

JSONL with one prediction per line and exactly these keys:

```json
{"user": 17, "n_obs": 3, "set": 42, "rec": 0}
```

- `user`: 0-based row in `data/eval/interaction/flight.jsonl` (0..623).
- `n_obs`: number of observed interaction rounds (0..5; 0 means no observations).
- `set`: index into `all_options` of `data/eval/heldout/flight.json` (0..99).
- `rec`: 0-based recommended flight (Flight 1 -> 0, Flight 2 -> 1, Flight 3 -> 2). Use `"rec": null` when the model's answer could not be parsed; it counts as a failure.

A full file has 624 × 6 × 100 = 374,400 lines. For a subset, declare it with `--users`, `--n-obs` and `--sets` (e.g. `0-49`, `1,5`, `all`). Every declared combination must appear exactly once, and lines outside the declared subset are errors.

## Common mistakes

- **1-based `rec`.** "Flight 1" must be written as `0`, not `1`.
- **User order.** `user` is the row number in the interaction file, not a position in any shuffled or re-sorted list.
- **Set order.** `set` follows the order of `all_options` in the held-out file; do not re-sort the sets or the options inside a set.

## Comparing runs

Every command takes the same `--users`, `--n-obs` and `--sets` flags as `evaluate_file.py` (default `all`, i.e. full files), and exits with code 1 on any validation error. Run files are passed as `NAME=PATH`. The `+-` values are the standard error of the mean over users, which is not comparable to the paper's error bars.

1. Score a single file:

   ```bash
   python scripts/evaluate_file.py path/to/run.jsonl --name MODEL
   ```

2. Compare several runs with each other and with the Bayesian and oracle references. The command prints success, agreement and fail rate for each run at each `n_obs`. It can also write the table as Markdown, CSV or JSON, a line plot and a bar plot at rounds 1 and 5. `--note` sets the caption under the plots, for example to say that this is a single seed, non-thinking, with prefilled answers:

   ```bash
   python scripts/compare_runs.py model-a=path/to/run_a.jsonl model-b=path/to/run_b.jsonl \
       --table-md outputs/compare.md --table-csv outputs/compare.csv --table-json outputs/compare.json \
       --plot outputs/compare.png --plot-rounds outputs/compare_rounds.png --note "single seed, non-thinking"
   ```

3. Paired comparison of two files on the same `(user, n_obs, set)` cases, for example text vs OCR input. The command prints success of A and B, the difference B - A with a paired SE over users, agreement per file, the share of changed recommendations and the direction of each change (correct->wrong, wrong->correct, wrong->wrong, null involved). If the two files do not cover the same cases it stops with an error. With `--intersect` it uses only the shared cases and reports how many there are:

   ```bash
   python scripts/paired_compare.py text=path/to/text_run.jsonl ocr=path/to/ocr_run.jsonl --table-md outputs/paired.md
   python scripts/paired_compare.py text=path/to/text_run.jsonl ocr=path/to/ocr_run.jsonl --users 0-49 --intersect
   ```

4. Deviation from approximate paper values. For each run with a matching name, and for `bayesian` / `oracle`, the command reports `deviation = ours - paper` and `deviation / SE`. This is a report, not a pass/fail test. The JSON format is documented in `scripts/compare_runs.py`. `docs/paper_approx_example.json` holds approximate values read from the paper's figures for `qwen2.5-7b`, `qwen2.5-32b` and `bayesian`:

   ```bash
   python scripts/compare_runs.py qwen2.5-7b=path/to/run_7b.jsonl qwen2.5-32b=path/to/run_32b.jsonl \
       --paper-approx docs/paper_approx_example.json
   ```

## Belief and decision metrics

`bayes_ref/belief_metrics.py` implements the regret decomposition of Sun et al. (arXiv 2609.38005, section 3) as pure functions. Prediction files are evaluated with it as described in [Evaluating beliefs](#evaluating-beliefs).

- A loss matrix gives the loss of each action in each state. The expected loss of an action under a belief is its loss averaged over the states, weighted by the belief.
- The optimal action has the lowest expected loss under the true posterior. The belief-implied action has the lowest expected loss under the model's stated belief.
- Total regret is how much worse the model's action is than the optimal action, measured under the true posterior.
- Belief regret is how much worse the belief-implied action is than the optimal action, again under the true posterior. It is caused only by the stated belief being wrong.
- Optimization residual is how much worse the model's action is than its own belief-implied action. It can be negative when the action is better than the stated belief would suggest. Total regret = belief regret + optimization residual, exactly.
- Each regret is divided by the largest loss range over the states, so total and belief regret lie in [0, 1] and the residual in [-1, 1].
- If several actions are tied under the stated belief, the belief regret averages over them (uniform tie-breaking). This is our convention; the paper does not discuss ties.
- Records with a missing action or belief are excluded from all three regrets and counted separately by default (`config.FAILED_RECORD_REGRET_POLICY = "exclude"`). The alternative policy `"chance"` counts them as a uniformly random action with a uniform belief. Both are our choice, not the paper's.
- Also provided: `belief_mse` (mean squared error over states; for two states it equals the paper's Belief_MSE) and `kl_divergence` (KL from the true posterior to the stated belief, in nats, with the stated belief clipped at `config.KL_CLIP_EPS`; not a metric of the paper).

The paper uses two states and nine threshold losses (`threshold_loss(c_fp, c_fn)` with c_fp + c_fn = 10). Its discussion says that the decomposition applies to any finite state and action space; our use for K options is that generalization. Mapping to our tasks: the states are the options, and the true state is the option the user would pick. The true posterior is the exact Bayesian Assistant's predictive probability of each option, the stated belief is the model's stated option probabilities, and the action is the recommended option. With `zero_one_loss(K)`, the expected loss of recommending an option is 1 minus its probability of being the user's choice.

## Evaluating beliefs

```bash
python scripts/evaluate_beliefs.py PREDICTIONS.jsonl --users 0-49 --n-obs 1,5 --sets 0-99 --failed-policy exclude --out-json outputs/beliefs.json
```

The regrets measure how far a model's decisions are from the Bayesian-optimal decisions under p*. They are not accuracy. A model can have zero regret and still miss the user's stored choice, because p* is uncertain.

### File schema

This is the predictions format above with two optional keys:

```json
{"user": 17, "n_obs": 3, "set": 42, "rec": 0, "belief": [0.7, 0.2, 0.1], "truncated": false}
```

- `belief`: K probabilities, one per option, in presentation order and indexed like `rec` (`belief[0]` is Flight 1). Use `null` if no belief could be parsed. A missing key counts as `null`.
- `truncated`: `true` if the model's answer was cut off. It is passed through and counted, and does not change any metric.
- A record with `rec` null or `belief` null is failed. Files without `belief` keys are still valid and `evaluate_file.py` scores them exactly as before. `evaluate_file.py` does not accept the extra keys, so use `evaluate_beliefs.py` for files that have them. `evaluate_beliefs.py` reports their accuracy too, but every record counts as failed for the regrets.
- Beliefs are checked with `config.PROB_SUM_ATOL` and `config.RENORMALIZE_SUM_TOL` (both our choice). A belief with |sum − 1| ≤ `PROB_SUM_ATOL` is used as given. A belief with |sum − 1| ≤ `RENORMALIZE_SUM_TOL` = 0.05 is divided by its sum and counted as renormalized. Any other belief is invalid, and the record is failed: a larger deviation, a negative or non-finite entry, or a wrong length. Percentages such as `[70, 20, 10]` are invalid.

**Independent format.** The action and the belief come from two separate queries to the model on the same interaction history: one asks for the recommendation, the other asks for the option probabilities. The runner joins the two answers into one line per `(user, n_obs, set)` case. So `rec` need not be the argmax of `belief`, and the gap between them is what `R_opt` measures.

### What is computed

For a case `(user, n_obs, set)`, `p*[k]` is the probability that the user picks option k of the held-out set, given the first `n_obs` observed rounds:

\[ p^*[k] = \sum_\theta \text{posterior}(\theta) \cdot P(\text{pick } k \mid \theta, \text{set}), \]

where \(P(\text{pick } k \mid \theta, \text{set}) = 1/|\text{best}(\theta)|\) if k is one of the best options under θ, and 0 otherwise. The posterior weights are the Bayesian Assistant's exact integer weights. The numerator of p* is an exact integer (`bayes_ref/flight_beliefs.py`). The posterior is cached per `(user, n_obs)`, and p* is computed only for the cases in the file.

The loss is `zero_one_loss(K)` over the K options. The loss range M is 1, so raw and normalized regrets coincide. With a stated belief \(\hat p\) and the recommended option \(\hat a\):

- \(L(a, p) = 1 - p[a]\). Under p*, the optimal action is \(a^* = \arg\max_k p^*[k]\), and the belief-implied action is \(a_p = \arg\max_k \hat p[k]\), averaged uniformly over ties.
- \(R_\text{total} = p^*[a^*] - p^*[\hat a]\) is the probability of the user's choice lost by recommending \(\hat a\) instead of the most likely option.
- \(R_\text{belief} = p^*[a^*] - p^*[a_p]\) is the loss caused by the stated belief putting its maximum on the wrong option.
- \(R_\text{opt} = p^*[a_p] - p^*[\hat a] = R_\text{total} - R_\text{belief}\) is the loss caused by recommending something other than what the stated belief implies.
- `belief_mse` is the mean over the K options of \((\hat p[k] - p^*[k])^2\). `kl_divergence` is \(\text{KL}(p^* \| \hat p)\) in nats.

`argmax p*` is not the Bayesian Assistant's recommendation. The assistant maximizes the posterior-mean reward, which is the paper's definition. The two agree on 0 % of cases at n_obs 0 (the assistant ties all options there, while p* is the non-uniform prior predictive) and on 90–96 % at n_obs 1–5. Recommending `argmax p*` has expected accuracy 0.408 / 0.577 / 0.812 at n_obs 0 / 1 / 5, compared with the assistant's 0.333 / 0.569 / 0.808. Under p*, the assistant itself therefore has R_total 0.073 / 0.007 / 0.004, not 0.

### Output

For each `n_obs` the script prints the mean ± SE over users of the normalized R_total, R_belief and R_opt, together with accuracy, `belief_mse` and `kl_divergence`. As in `evaluate.py`, each user's cases are averaged first, then the mean and SE are taken across users, with excluded cases left out. Accuracy is `rec == stored label` with a null `rec` counting 0. It is the same number as the success from `evaluate_file.py`, and it ignores beliefs and the failed policy.

The script always reports these counts:

- `n_failed`, `n_excluded` and `n_renormalized`.
- Totals for null `rec`, null or missing belief, invalid belief, and truncated records.

With `--failed-policy exclude` (the default), failed records are left out of the regrets and belief errors, so `n_excluded = n_failed`. With `chance`, each failed record counts as a uniformly random recommendation with a uniform belief. Its regrets are the expectation over the random recommendation, so `n_excluded = 0`. The library in `bayes_ref/belief_eval.py` takes arrays (p* of shape (N, K), beliefs, actions, a loss matrix) and assumes nothing about the flight task or K = 3.

## Validation

Expected success over 624 users × 100 held-out sets:

| n_obs | Bayesian assistant (ours) | Paper (approx.) |
|------:|--------------------------:|----------------:|
| 0     | 0.333                     | 0.33            |
| 1     | 0.569                     | 0.58            |
| 5     | 0.808                     | 0.81            |

The oracle (scores with the user's true preferences) reaches 0.973, not 1.0, because some held-out sets contain tied best options.

## Known limitations

- The tie-breaking rule in the likelihood and the hypothesis that the paper's training data was generated by posterior sampling are inferences from the data. The paper does not confirm them.
- Results use a single seed of the released eval data; the paper averages over three seeds.

## Repo layout

```
bayes_ref/   core library: world, user choice, Bayesian and oracle assistants, evaluation, plotting
scripts/     command-line entry points and read-only data diagnostics
tests/       pytest suite (data-dependent tests skip without ./data)
data/        Zenodo data (gitignored, not in the repo)
outputs/     generated curves, plots and example prediction files (gitignored)
```
