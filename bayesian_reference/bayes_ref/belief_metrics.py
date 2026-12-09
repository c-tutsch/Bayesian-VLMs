"""Belief and decision metrics: the regret decomposition of Sun et al. (arXiv 2609.38005, section 3).

Setting: a finite state space S (|S| states y) and a finite action space A (|A| actions a). A loss matrix of shape
(|A|, |S|) holds loss[a, y], the loss of action a when the true state is y. Beliefs are probability vectors of
shape (|S|,).

The paper uses binary states (S = {0, 1}, belief = P(y = 1)) and binary threshold losses. Its discussion states
that the decomposition applies to any finite state and action space; using it for K options (states = the option
the user picks) is our generalization, not an experiment of the paper.

Ties are not discussed in the paper. Our convention: if several actions minimize L(a, p_hat) (within
config.BELIEF_TIE_ATOL), L(a_p, p_star) is the uniform average of L(a, p_star) over the tied actions, i.e. the
expected loss under uniform tie-breaking. Ties in a_star do not matter, since every tied a_star has the same loss.

Failed records (null action or null belief) are handled only by regret_decomposition_batch, according to
config.FAILED_RECORD_REGRET_POLICY ("exclude" or "chance"; our choice, not the paper's).
"""

from typing import Optional, Sequence

import numpy as np

from bayes_ref import config


def _check_loss(loss: np.ndarray) -> np.ndarray:
    loss = np.asarray(loss, dtype=np.float64)
    if loss.ndim != 2 or loss.shape[0] < 1 or loss.shape[1] < 1:
        raise ValueError(f"loss must have shape (n_actions, n_states) with both >= 1, got shape {loss.shape}")
    if not np.all(np.isfinite(loss)):
        raise ValueError(f"loss must be finite, got {loss!r}")
    return loss


def _check_prob(p: np.ndarray, n_states: int, name: str) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    if p.shape != (n_states,):
        raise ValueError(f"{name} must have shape ({n_states},), got shape {p.shape}")
    if not np.all(np.isfinite(p)):
        raise ValueError(f"{name} must be finite, got {p!r}")
    if np.any(p < 0):
        raise ValueError(f"{name} must be non-negative, got {p!r}")
    total = float(p.sum())
    if abs(total - 1.0) > config.PROB_SUM_ATOL:
        raise ValueError(f"{name} must sum to 1 within {config.PROB_SUM_ATOL}, got sum {total!r} for {p!r}")
    return p


def _check_action(action: int, n_actions: int) -> int:
    if isinstance(action, (bool, np.bool_)) or not isinstance(action, (int, np.integer)):
        raise ValueError(f"action must be an integer index, got {action!r} of type {type(action).__name__}")
    if not 0 <= action < n_actions:
        raise ValueError(f"action must be in 0..{n_actions - 1}, got {action}")
    return int(action)


def expected_losses(loss: np.ndarray, p: np.ndarray) -> np.ndarray:
    """L(a, p) = sum_y p[y] * loss[a, y] for every action. loss (|A|, |S|), p (|S|,) -> shape (|A|,)."""
    loss = _check_loss(loss)
    p = _check_prob(p, loss.shape[1], "p")
    n_actions, n_states = loss.shape
    out = np.zeros(n_actions)
    for a in range(n_actions):
        for y in range(n_states):
            out[a] += p[y] * loss[a, y]
    return out


def optimal_actions(loss: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Sorted indices of all actions minimizing L(a, p) within config.BELIEF_TIE_ATOL. Shape (n_tied,).

    loss (|A|, |S|), p (|S|,).
    """
    losses = expected_losses(loss, p)
    return np.flatnonzero(losses <= losses.min() + config.BELIEF_TIE_ATOL)


def regret_normalizer(loss: np.ndarray) -> float:
    """M(loss) = max over states y of [max_a loss[a, y] - min_a loss[a, y]]. loss (|A|, |S|).

    Raises ValueError if M = 0 (every action has the same loss in every state), where normalization is undefined.
    """
    loss = _check_loss(loss)
    m = 0.0
    for y in range(loss.shape[1]):
        m = max(m, float(loss[:, y].max() - loss[:, y].min()))
    if m == 0.0:
        raise ValueError("M(loss) = 0: all actions have equal loss in every state, normalized regret is undefined")
    return m


def regret_decomposition(loss: np.ndarray, p_star: np.ndarray, p_hat: np.ndarray, action: int) -> dict:
    """Raw and normalized R_total, R_belief, R_opt for one case.

    loss (|A|, |S|); p_star, p_hat (|S|,) true posterior and reported belief; action = reported action a_hat.
    Returns a dict with float keys r_total, r_belief, r_opt, r_total_norm, r_belief_norm, r_opt_norm, m, and
    a_star, a_p (lists of the tied optimal and belief-implied actions).
    """
    loss = _check_loss(loss)
    n_actions, n_states = loss.shape
    p_star = _check_prob(p_star, n_states, "p_star")
    p_hat = _check_prob(p_hat, n_states, "p_hat")
    action = _check_action(action, n_actions)

    l_star = expected_losses(loss, p_star)
    a_star = optimal_actions(loss, p_star)
    a_p = optimal_actions(loss, p_hat)

    loss_opt = float(l_star.min())
    loss_hat = float(l_star[action])
    loss_p = 0.0
    for a in a_p:
        loss_p += float(l_star[a])
    loss_p /= len(a_p)

    r_total = loss_hat - loss_opt
    r_belief = loss_p - loss_opt
    r_opt = loss_hat - loss_p
    m = regret_normalizer(loss)
    return {
        "r_total": r_total,
        "r_belief": r_belief,
        "r_opt": r_opt,
        "r_total_norm": r_total / m,
        "r_belief_norm": r_belief / m,
        "r_opt_norm": r_opt / m,
        "m": m,
        "a_star": [int(a) for a in a_star],
        "a_p": [int(a) for a in a_p],
    }


_BATCH_KEYS = ("r_total", "r_belief", "r_opt", "r_total_norm", "r_belief_norm", "r_opt_norm")


def regret_decomposition_batch(
    loss: np.ndarray,
    p_star: np.ndarray,
    p_hat: Sequence[Optional[np.ndarray]],
    actions: Sequence[Optional[int]],
    policy: str = config.FAILED_RECORD_REGRET_POLICY,
) -> dict:
    """regret_decomposition for N cases sharing one loss matrix (|A|, |S|).

    p_star (N, |S|); p_hat: N beliefs of shape (|S|,) or None; actions: N action indices or None.
    A case with a None belief or a None action is a failed record. With policy "exclude" it is left out of all
    regrets (its entries are NaN). With policy "chance" it is kept as a uniform belief over the states and a
    uniformly random action: its regrets are the average of regret_decomposition over all |A| actions.
    Any other invalid input raises ValueError.
    Returns a dict with arrays of shape (N,) for r_total, r_belief, r_opt and their *_norm versions, bool arrays
    "included" and "failed" (N,), and the ints n_included, n_excluded, n_failed.
    """
    if policy not in config.FAILED_RECORD_REGRET_POLICIES:
        raise ValueError(f"policy must be one of {config.FAILED_RECORD_REGRET_POLICIES}, got {policy!r}")
    loss = _check_loss(loss)
    p_star = np.asarray(p_star, dtype=np.float64)
    if p_star.ndim != 2 or p_star.shape[1] != loss.shape[1]:
        raise ValueError(f"p_star must have shape (N, {loss.shape[1]}), got shape {p_star.shape}")
    n = p_star.shape[0]
    if len(p_hat) != n or len(actions) != n:
        raise ValueError(f"p_star, p_hat and actions must have the same length, got {n}, {len(p_hat)}, {len(actions)}")

    out = {k: np.full(n, np.nan) for k in _BATCH_KEYS}
    included = np.zeros(n, dtype=bool)
    failed = np.zeros(n, dtype=bool)
    for i in range(n):
        if p_hat[i] is None or actions[i] is None:
            failed[i] = True
            if policy == "exclude":
                continue
            try:
                res = _chance_decomposition(loss, p_star[i])
            except ValueError as e:
                raise ValueError(f"case {i}: {e}") from e
        else:
            try:
                res = regret_decomposition(loss, p_star[i], p_hat[i], actions[i])
            except ValueError as e:
                raise ValueError(f"case {i}: {e}") from e
        for k in _BATCH_KEYS:
            out[k][i] = res[k]
        included[i] = True
    out["included"] = included
    out["failed"] = failed
    out["n_included"] = int(included.sum())
    out["n_excluded"] = int(n - included.sum())
    out["n_failed"] = int(failed.sum())
    return out


def _chance_decomposition(loss: np.ndarray, p_star: np.ndarray) -> dict:
    """Regrets of a uniform belief and a uniformly random action, in expectation over the action. loss (|A|, |S|)."""
    n_actions, n_states = loss.shape
    uniform = np.full(n_states, 1.0 / n_states)
    res = {k: 0.0 for k in _BATCH_KEYS}
    for a in range(n_actions):
        single = regret_decomposition(loss, p_star, uniform, a)
        for k in _BATCH_KEYS:
            res[k] += single[k] / n_actions
    return res


def zero_one_loss(k: int) -> np.ndarray:
    """Loss 0 if the action equals the state, else 1, for k >= 2 options. Shape (k, k); M = 1."""
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 2:
        raise ValueError(f"k must be an integer >= 2, got {k!r}")
    loss = np.ones((k, k))
    for a in range(k):
        loss[a, a] = 0.0
    return loss


def threshold_loss(c_fp: float, c_fn: float) -> np.ndarray:
    """The paper's binary threshold loss. Shape (2, 2), rows = actions, columns = states.

    State 1 = positive, action 1 = act as if positive. Correct actions cost 0, a false positive (action 1, state 0)
    costs c_fp, a false negative (action 0, state 1) costs c_fn. M = max(c_fp, c_fn). Action 1 is optimal iff
    P(y = 1) > c_fp / (c_fp + c_fn).
    """
    for name, c in (("c_fp", c_fp), ("c_fn", c_fn)):
        if not np.isfinite(c) or c < 0:
            raise ValueError(f"{name} must be finite and >= 0, got {c!r}")
    return np.array([[0.0, float(c_fn)], [float(c_fp), 0.0]])


def belief_mse(p_hat: np.ndarray, p_star: np.ndarray) -> float:
    """Mean over states of (p_hat[y] - p_star[y])**2. p_hat, p_star (|S|,).

    For binary states this equals the paper's Belief_MSE = (p_hat - p_star)**2 on P(y = 1).
    """
    p_star = np.asarray(p_star, dtype=np.float64)
    if p_star.ndim != 1:
        raise ValueError(f"p_star must be 1-D, got shape {p_star.shape}")
    p_star = _check_prob(p_star, len(p_star), "p_star")
    p_hat = _check_prob(p_hat, len(p_star), "p_hat")
    total = 0.0
    for y in range(len(p_star)):
        total += (p_hat[y] - p_star[y]) ** 2
    return total / len(p_star)


def kl_divergence(p_star: np.ndarray, p_hat: np.ndarray) -> float:
    """KL(p_star || p_hat) in nats. p_star, p_hat (|S|,).

    Terms with p_star[y] = 0 contribute 0. p_hat is clipped from below at config.KL_CLIP_EPS (not renormalized),
    so a stated probability of 0 gives a finite value. Not a metric of the paper.
    """
    p_star = np.asarray(p_star, dtype=np.float64)
    if p_star.ndim != 1:
        raise ValueError(f"p_star must be 1-D, got shape {p_star.shape}")
    p_star = _check_prob(p_star, len(p_star), "p_star")
    p_hat = _check_prob(p_hat, len(p_star), "p_hat")
    total = 0.0
    for y in range(len(p_star)):
        if p_star[y] > 0:
            total += p_star[y] * np.log(p_star[y] / max(p_hat[y], config.KL_CLIP_EPS))
    return float(total)
