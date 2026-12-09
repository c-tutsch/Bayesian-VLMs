"""Evaluation of stated beliefs and actions with the regret decomposition (bayes_ref/belief_metrics.py), on arrays.

Task-agnostic: a case i of N has a true posterior predictive p_star[i] over K states, a stated belief (K,) or None,
an action index or None, and all cases share one loss matrix (A, K). Nothing here assumes the flight task or K = 3;
the flight adapter that builds p_star from the Bayesian Assistant is bayes_ref/flight_beliefs.py.

A case is failed if its action or its belief is None (including beliefs rejected by parse_belief). Failed cases
are handled by config.FAILED_RECORD_REGRET_POLICY: "exclude" leaves them out (NaN), "chance" scores them as a
uniformly random action with a uniform belief.
"""

from collections.abc import Sequence
from typing import Any, Optional

import numpy as np

from bayes_ref import config
from bayes_ref.belief_metrics import belief_mse, kl_divergence, regret_decomposition_batch

BELIEF_OK = "ok"
BELIEF_RENORMALIZED = "renormalized"
BELIEF_INVALID = "invalid"

REGRET_KEYS = ("r_total", "r_belief", "r_opt", "r_total_norm", "r_belief_norm", "r_opt_norm")


def _is_number(v: Any) -> bool:
    return not isinstance(v, (bool, np.bool_)) and isinstance(v, (int, float, np.integer, np.floating))


def parse_belief(values: Any, k: int) -> tuple[Optional[np.ndarray], str]:
    """Validate a stated belief of k probabilities. Returns (belief (k,) float64 or None, status).

    status BELIEF_OK: |sum - 1| <= config.PROB_SUM_ATOL, returned as given. BELIEF_RENORMALIZED: |sum - 1| <=
    config.RENORMALIZE_SUM_TOL, returned divided by its sum. BELIEF_INVALID (belief None): not a sequence of k
    finite non-negative numbers, or a larger deviation of the sum (percentages are invalid).
    """
    if isinstance(values, np.ndarray):
        if values.dtype.kind not in "iuf":
            return None, BELIEF_INVALID
        items = values.tolist()
    elif isinstance(values, (list, tuple)):
        items = list(values)
    else:
        return None, BELIEF_INVALID
    if len(items) != k or not all(_is_number(v) for v in items):
        return None, BELIEF_INVALID
    p = np.array(items, dtype=np.float64)
    if not np.all(np.isfinite(p)) or np.any(p < 0):
        return None, BELIEF_INVALID
    total = float(p.sum())
    if abs(total - 1.0) <= config.PROB_SUM_ATOL:
        return p, BELIEF_OK
    if abs(total - 1.0) <= config.RENORMALIZE_SUM_TOL:
        return p / total, BELIEF_RENORMALIZED
    return None, BELIEF_INVALID


def evaluate_cases(
    p_star: np.ndarray,
    beliefs: Sequence[Optional[np.ndarray]],
    actions: Sequence[Optional[int]],
    loss: np.ndarray,
    policy: str = config.FAILED_RECORD_REGRET_POLICY,
) -> dict[str, Any]:
    """Per-case regrets, belief_mse and kl_divergence.

    p_star (N, K) true posterior predictive; beliefs: N valid beliefs (K,) or None (see parse_belief); actions:
    N action indices into the rows of loss, or None; loss (A, K).
    Returns arrays of shape (N,): r_total, r_belief, r_opt and their *_norm versions (normalized by M(loss)),
    belief_mse, kl_divergence (KL(p_star || belief), nats), bool "failed" and "included"; ints n_cases, n_failed,
    n_excluded. Excluded cases are NaN. Under "chance" a failed case uses the uniform belief for belief_mse and KL.
    """
    p_star = np.asarray(p_star, dtype=np.float64)
    batch = regret_decomposition_batch(loss, p_star, beliefs, actions, policy)
    n, k = p_star.shape
    uniform = np.full(k, 1.0 / k)
    mse = np.full(n, np.nan)
    kl = np.full(n, np.nan)
    for i in range(n):
        if not batch["included"][i]:
            continue
        b = uniform if batch["failed"][i] else beliefs[i]
        mse[i] = belief_mse(b, p_star[i])
        kl[i] = kl_divergence(p_star[i], b)
    out = {key: batch[key] for key in REGRET_KEYS}
    out.update(
        belief_mse=mse,
        kl_divergence=kl,
        failed=batch["failed"],
        included=batch["included"],
        n_cases=n,
        n_failed=batch["n_failed"],
        n_excluded=batch["n_excluded"],
    )
    return out


def mean_se_over_users(values: np.ndarray) -> dict[str, np.ndarray]:
    """Per-user mean, then mean and SE over users, per condition. values (U, R, C) with NaN for excluded cases.

    U users, R conditions (e.g. n_obs), C cases per user and condition. Each user's mean is over its non-NaN cases;
    users without any are left out. se = std of the per-user means (ddof=config.SE_DDOF) / sqrt(n_users), NaN when
    n_users - ddof <= 0. Without NaN this equals evaluate.success_rate_curve.
    Returns mean (R,), se (R,), n_users (R,) int64.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError(f"values must have shape (U, R, C), got shape {values.shape}")
    n_users, n_cond, _ = values.shape
    mean = np.full(n_cond, np.nan)
    se = np.full(n_cond, np.nan)
    count = np.zeros(n_cond, dtype=np.int64)
    for r in range(n_cond):
        per_user = []
        for u in range(n_users):
            v = values[u, r][~np.isnan(values[u, r])]
            if len(v):
                per_user.append(v.mean())
        count[r] = len(per_user)
        if per_user:
            pu = np.array(per_user)
            mean[r] = pu.mean()
            if len(pu) - config.SE_DDOF > 0:
                se[r] = pu.std(ddof=config.SE_DDOF) / np.sqrt(len(pu))
    return {"mean": mean, "se": se, "n_users": count}
