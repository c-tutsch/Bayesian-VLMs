"""Flight adapter for belief evaluation: exact posterior predictive p*, prediction files with beliefs, per-n_obs report.

p*[k] for a case (user, n_obs, set) is the probability that the user picks option k of heldout set `set`, given the
first n_obs observed rounds:
    p*[k] = sum_theta posterior(theta) * P(pick k | theta, set),
    P(pick k | theta, set) = 1/|best(theta, set)| if k is a best option under theta, else 0.
The posterior weights are the integer weights of the BayesianAssistant (tie rule config.TIE_RULE_LIKELIHOOD), and
P(pick k | theta, set) * WEIGHT_SCALE is likelihood_weights(set, k, Theta, "exact"), so the numerator of p* is an
exact integer and only the final division is float64.

Note: argmax p* is not the BayesianAssistant's recommendation (argmax of the posterior-mean reward); the two differ
on some cases, e.g. at n_obs = 0 every option is a candidate of the assistant while p* is not uniform.

Predictions file: the BVLM-9 records {"user", "n_obs", "set", "rec"} with two optional keys, "belief" (list of K
floats, option probabilities in presentation order, indexed like rec, or null) and "truncated" (bool).
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from bayes_ref import config
from bayes_ref.assistant import BayesianAssistant, likelihood_weights
from bayes_ref.belief_eval import (
    BELIEF_INVALID,
    BELIEF_RENORMALIZED,
    REGRET_KEYS,
    evaluate_cases,
    mean_se_over_users,
    parse_belief,
)
from bayes_ref.belief_metrics import zero_one_loss
from bayes_ref.data_io import load_eval_interactions, load_heldout
from bayes_ref.evaluate import _describe, _resolve_subset, heldout_labels, success_rate_curve
from bayes_ref.world import build_theta

_ROOT = Path(__file__).resolve().parent.parent
_REQUIRED_KEYS = ("user", "n_obs", "set", "rec")
_OPTIONAL_KEYS = ("belief", "truncated")
BELIEF_NULL = "null"


class FlightPosteriorPredictive:
    """Exact p* for flight cases. Posterior weights cached per (user, n_obs), choice weights per heldout set."""

    def __init__(
        self, interaction: dict[str, np.ndarray], heldout: dict[str, np.ndarray], rule: str | None = None
    ) -> None:
        self.interaction = interaction
        self.heldout = heldout
        self.rule = config.TIE_RULE_LIKELIHOOD if rule is None else rule
        self.Theta = build_theta()
        self._weights: dict[tuple[int, int], np.ndarray] = {}
        self._choice: dict[int, np.ndarray] = {}

    def weights(self, user: int, n_obs: int) -> np.ndarray:
        """Integer posterior weights of the BayesianAssistant after the first n_obs rounds of user. Shape (U,) int64, read-only."""
        key = (int(user), int(n_obs))
        if key not in self._weights:
            assistant = BayesianAssistant(self.rule, self.Theta)
            for j in range(n_obs):
                assistant.update(self.interaction["options"][user, j], int(self.interaction["user_idx"][user, j]))
            w = assistant.weights
            w.flags.writeable = False
            self._weights[key] = w
        return self._weights[key]

    def choice_weights(self, set_idx: int) -> np.ndarray:
        """WEIGHT_SCALE * P(pick k | theta, set) as exact integers. Shape (K, U) int64, read-only; columns sum to WEIGHT_SCALE."""
        set_idx = int(set_idx)
        if set_idx not in self._choice:
            options = self.heldout["options"][set_idx]
            c = np.stack([likelihood_weights(options, k, self.Theta, "exact") for k in range(len(options))])
            if not np.all(c.sum(axis=0) == config.WEIGHT_SCALE):
                raise ValueError(f"set {set_idx}: tie sizes do not divide WEIGHT_SCALE={config.WEIGHT_SCALE}")
            c.flags.writeable = False
            self._choice[set_idx] = c
        return self._choice[set_idx]

    def numerators(self, user: int, n_obs: int, set_idx: int) -> np.ndarray:
        """Exact integer numerators of p*; their sum WEIGHT_SCALE * sum(weights) is the denominator. Shape (K,) int64."""
        return self.choice_weights(set_idx) @ self.weights(user, n_obs)

    def p_star(self, user: int, n_obs: int, set_idx: int) -> np.ndarray:
        """p* of one case. Shape (K,) float64, non-negative, sums to 1."""
        num = self.numerators(user, n_obs, set_idx)
        return num / num.sum()

    def p_star_cases(self, cases: Sequence[tuple[int, int, int]]) -> np.ndarray:
        """p* of (user, n_obs, set) cases. Shape (N, K) float64."""
        k = self.heldout["options"].shape[1]
        out = np.zeros((len(cases), k))
        for i, (u, n, s) in enumerate(cases):
            out[i] = self.p_star(u, n, s)
        return out


def read_belief_predictions(
    path: str | Path,
    users: Sequence[int] | None = None,
    n_obs: Sequence[int] | None = None,
    sets: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Read a predictions file with optional "belief" / "truncated" keys for an explicitly declared subset.

    The subset rules and file errors are those of evaluate.read_predictions (None = full range; records outside
    the subset, duplicates and missing records are errors). Additional errors: unknown keys, belief neither null
    nor a list of numbers, truncated not a bool. A belief that parse_belief rejects is not a file error: the
    record is failed.
    Returns arrays of shape (len(users), len(n_obs), len(sets)): recs int64 (-1 where rec is null), rec_null
    bool, beliefs object (valid (K,) float64 belief or None), belief_status str ("ok", "renormalized",
    "invalid", "null"; a missing key counts as "null"), truncated bool (False if the key is missing), failed
    bool (rec null or no valid belief); and users, n_obs, sets (the declared ids).
    """
    users_t, obs_t, sets_t = _resolve_subset(users, n_obs, sets)
    u_pos = {u: i for i, u in enumerate(users_t)}
    o_pos = {n: i for i, n in enumerate(obs_t)}
    s_pos = {k: i for i, k in enumerate(sets_t)}
    shape = (len(users_t), len(obs_t), len(sets_t))
    k_opts = config.N_OPTIONS_PER_SET
    recs = np.full(shape, -1, dtype=np.int64)
    rec_null = np.zeros(shape, dtype=bool)
    beliefs = np.full(shape, None, dtype=object)
    status = np.full(shape, BELIEF_NULL, dtype=object)
    truncated = np.zeros(shape, dtype=bool)
    seen = np.zeros(shape, dtype=bool)
    problems: dict[str, list] = {}

    def problem(kind: str, detail: str) -> None:
        problems.setdefault(kind, [0, detail])[0] += 1

    path = Path(path)
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            where = f"line {line_no}: {line.strip()[:200]}"
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                problem("invalid JSON", f"{where} ({e})")
                continue
            if (not isinstance(rec, dict) or not set(_REQUIRED_KEYS) <= set(rec)
                    or not set(rec) <= set(_REQUIRED_KEYS + _OPTIONAL_KEYS)):
                problem("wrong keys", f"{where} (expected {list(_REQUIRED_KEYS)}, optionally {list(_OPTIONAL_KEYS)})")
                continue
            u, n, k, r = (rec[key] for key in _REQUIRED_KEYS)
            b, t = rec.get("belief"), rec.get("truncated", False)
            if not all(type(v) is int for v in (u, n, k)) or not (r is None or type(r) is int):
                problem("wrong types", f"{where} (user, n_obs, set must be int; rec int or null)")
                continue
            if not (b is None or (isinstance(b, list) and all(type(v) in (int, float) for v in b))):
                problem("wrong types", f"{where} (belief must be null or a list of numbers)")
                continue
            if type(t) is not bool:
                problem("wrong types", f"{where} (truncated must be true or false)")
                continue
            if r is not None and not 0 <= r < k_opts:
                problem("rec out of range", f"{where} (rec must be null or 0..{k_opts - 1}, zero-based)")
                continue
            if u not in u_pos or n not in o_pos or k not in s_pos:
                problem("outside declared subset", where)
                continue
            idx = (u_pos[u], o_pos[n], s_pos[k])
            if seen[idx]:
                problem("duplicate", f"{where} (user={u} n_obs={n} set={k} already present)")
                continue
            seen[idx] = True
            if r is None:
                rec_null[idx] = True
            else:
                recs[idx] = r
            if b is not None:
                beliefs[idx], status[idx] = parse_belief(b, k_opts)
            truncated[idx] = t
    missing = np.argwhere(~seen)
    if len(missing):
        a, i, c = missing[0]
        problems["missing"] = [len(missing), f"user={users_t[a]} n_obs={obs_t[i]} set={sets_t[c]}"]
    if problems:
        declared = f"users={_describe(users_t)}, n_obs={_describe(obs_t)}, sets={_describe(sets_t)}"
        lines = [f"  {kind}: {count} record(s), first {first}" for kind, (count, first) in problems.items()]
        hint = ""
        if "missing" in problems:
            hint = "\n  (a file covering only a subset must be read with that subset declared via users/n_obs/sets)"
        raise ValueError(
            f"{path}: invalid predictions file for the declared subset ({declared}, {seen.size} records expected):\n"
            + "\n".join(lines) + hint
        )
    failed = rec_null | np.vectorize(lambda x: x is None, otypes=[bool])(beliefs)
    return {
        "recs": recs,
        "rec_null": rec_null,
        "beliefs": beliefs,
        "belief_status": status,
        "truncated": truncated,
        "failed": failed,
        "users": users_t,
        "n_obs": obs_t,
        "sets": sets_t,
    }


def evaluate_belief_file(
    path: str | Path,
    interaction: dict[str, np.ndarray] | None = None,
    heldout: dict[str, np.ndarray] | None = None,
    rule: str | None = None,
    *,
    users: Sequence[int] | None = None,
    n_obs: Sequence[int] | None = None,
    sets: Sequence[int] | None = None,
    policy: str = config.FAILED_RECORD_REGRET_POLICY,
) -> dict[str, Any]:
    """Regret decomposition, accuracy and belief errors of a predictions file on a declared subset, per n_obs.

    Zero-one loss over the K options (M = 1, so raw and normalized regrets coincide). p* from
    FlightPosteriorPredictive with tie rule `rule`. Failed records (rec null, belief null / missing / invalid)
    follow `policy` ("exclude" or "chance").
    Returns, with R' = len(n_obs):
        n_obs: list of the declared n_obs; n_users, n_sets, n_lines; policy
        r_total_norm, r_belief_norm, r_opt_norm, belief_mse, kl_divergence: {"mean", "se", "n_users"} (R',),
            per-user mean over the included cases, then mean and SE over users (mean_se_over_users)
        accuracy: {"mean", "se"} (R',), rec == stored label with rec null counting 0, i.e. the "success" of
            evaluate.evaluate_predictions; it ignores beliefs and the policy
        counts: {name: list (R',)} for n_cases, n_failed, n_excluded, n_renormalized, n_rec_null,
            n_belief_null, n_belief_invalid, n_truncated; totals: the same summed over n_obs
        per_case: arrays (U', R', S') of the regrets, belief_mse, kl_divergence, failed, included, and p_star
            (U', R', S', K)
    """
    users_t, obs_t, sets_t = _resolve_subset(users, n_obs, sets)
    if interaction is None:
        interaction = load_eval_interactions(_ROOT / config.EVAL_INTERACTION_PATH)
    if heldout is None:
        heldout = load_heldout(_ROOT / config.EVAL_HELDOUT_PATH)
    pred = read_belief_predictions(path, users_t, obs_t, sets_t)
    shape = pred["recs"].shape
    k = heldout["options"].shape[1]

    cases = [(u, n, s) for u in users_t for n in obs_t for s in sets_t]
    p_star = FlightPosteriorPredictive(interaction, heldout, rule).p_star_cases(cases)
    flat_beliefs = list(pred["beliefs"].ravel())
    flat_actions = [None if f else int(r) for r, f in zip(pred["recs"].ravel(), pred["rec_null"].ravel())]
    res = evaluate_cases(p_star, flat_beliefs, flat_actions, zero_one_loss(k), policy)

    per_case = {key: res[key].reshape(shape) for key in (*REGRET_KEYS, "belief_mse", "kl_divergence", "failed", "included")}
    per_case["p_star"] = p_star.reshape(*shape, k)

    labels = heldout_labels(interaction, heldout)[np.ix_(users_t, sets_t)]
    hit = ((pred["recs"] == labels[:, None, :]) & ~pred["rec_null"]).astype(np.float64)

    status = pred["belief_status"]
    counts = {
        "n_cases": np.full(len(obs_t), len(users_t) * len(sets_t)),
        "n_failed": per_case["failed"].sum(axis=(0, 2)),
        "n_excluded": (~per_case["included"]).sum(axis=(0, 2)),
        "n_renormalized": (status == BELIEF_RENORMALIZED).sum(axis=(0, 2)),
        "n_rec_null": pred["rec_null"].sum(axis=(0, 2)),
        "n_belief_null": (status == BELIEF_NULL).sum(axis=(0, 2)),
        "n_belief_invalid": (status == BELIEF_INVALID).sum(axis=(0, 2)),
        "n_truncated": pred["truncated"].sum(axis=(0, 2)),
    }
    out: dict[str, Any] = {
        "n_obs": list(obs_t),
        "n_users": len(users_t),
        "n_sets": len(sets_t),
        "n_lines": int(np.prod(shape)),
        "policy": policy,
    }
    for key in ("r_total_norm", "r_belief_norm", "r_opt_norm", "belief_mse", "kl_divergence"):
        out[key] = mean_se_over_users(per_case[key])
    out["accuracy"] = success_rate_curve(hit)
    out["counts"] = {key: [int(v) for v in val] for key, val in counts.items()}
    out["totals"] = {key: int(sum(val)) for key, val in out["counts"].items()}
    out["per_case"] = per_case
    return out
