"""Tests for bayes_ref.belief_metrics (synthetic data only)."""

import math

import numpy as np
import pytest

from bayes_ref import config
from bayes_ref.belief_metrics import (
    belief_mse,
    expected_losses,
    kl_divergence,
    optimal_actions,
    regret_decomposition,
    regret_decomposition_batch,
    regret_normalizer,
    threshold_loss,
    zero_one_loss,
)

A, B, C = 0, 1, 2
P_STAR = np.array([0.6, 0.3, 0.1])
P_HAT = np.array([0.2, 0.5, 0.3])
ATOL = 1e-12


def _check(res, r_total, r_belief, r_opt):
    assert res["r_total"] == pytest.approx(r_total, abs=ATOL)
    assert res["r_belief"] == pytest.approx(r_belief, abs=ATOL)
    assert res["r_opt"] == pytest.approx(r_opt, abs=ATOL)


def test_config_constants():
    assert config.BELIEF_TIE_ATOL == 1e-12
    assert config.FAILED_RECORD_REGRET_POLICY == "exclude"
    assert config.FAILED_RECORD_REGRET_POLICY in config.FAILED_RECORD_REGRET_POLICIES
    assert 0 < config.KL_CLIP_EPS < 1
    assert 0 < config.PROB_SUM_ATOL < 1e-3


def test_worked_example():
    loss = zero_one_loss(3)
    np.testing.assert_allclose(expected_losses(loss, P_STAR), [0.4, 0.7, 0.9], atol=ATOL)
    np.testing.assert_array_equal(optimal_actions(loss, P_STAR), [A])
    np.testing.assert_array_equal(optimal_actions(loss, P_HAT), [B])

    res = regret_decomposition(loss, P_STAR, P_HAT, C)
    _check(res, 0.5, 0.3, 0.2)
    assert res["m"] == 1.0
    assert res["a_star"] == [A] and res["a_p"] == [B]
    assert res["r_total_norm"] == pytest.approx(0.5, abs=ATOL)

    _check(regret_decomposition(loss, P_STAR, P_HAT, B), 0.3, 0.3, 0.0)
    _check(regret_decomposition(loss, P_STAR, P_HAT, A), 0.0, 0.3, -0.3)
    _check(regret_decomposition(loss, P_STAR, P_STAR, C), 0.5, 0.0, 0.5)


def test_wrong_belief_same_action_has_zero_belief_regret():
    loss = zero_one_loss(3)
    p_hat = np.array([0.5, 0.3, 0.2])
    res = regret_decomposition(loss, P_STAR, p_hat, A)
    _check(res, 0.0, 0.0, 0.0)
    assert res["a_p"] == [A]
    assert belief_mse(p_hat, P_STAR) == pytest.approx(0.02 / 3, abs=ATOL)
    assert belief_mse(p_hat, P_STAR) > 0
    assert kl_divergence(P_STAR, p_hat) > 0


def test_additivity_and_bounds_random():
    rng = np.random.default_rng(config.DEFAULT_SEED)
    for _ in range(2000):
        n_actions = int(rng.integers(1, 6))
        n_states = int(rng.integers(1, 6))
        loss = rng.uniform(-5, 5, size=(n_actions, n_states))
        if rng.random() < 0.3:
            loss = np.round(loss)
        try:
            m = regret_normalizer(loss)
        except ValueError:
            continue
        p_star = rng.dirichlet(np.ones(n_states))
        p_hat = rng.dirichlet(np.ones(n_states))
        action = int(rng.integers(n_actions))
        res = regret_decomposition(loss, p_star, p_hat, action)
        assert res["m"] == m
        assert res["r_total"] == pytest.approx(res["r_belief"] + res["r_opt"], abs=1e-12)
        assert res["r_total_norm"] == pytest.approx(res["r_belief_norm"] + res["r_opt_norm"], abs=1e-12)
        assert -1e-12 <= res["r_total_norm"] <= 1 + 1e-12
        assert -1e-12 <= res["r_belief_norm"] <= 1 + 1e-12
        assert -1 - 1e-12 <= res["r_opt_norm"] <= 1 + 1e-12


@pytest.mark.parametrize("c_fp", range(0, 11))
def test_threshold_loss_normalization(c_fp):
    c_fn = 10 - c_fp
    loss = threshold_loss(c_fp, c_fn)
    np.testing.assert_array_equal(loss, [[0, c_fn], [c_fp, 0]])
    m = regret_normalizer(loss)
    assert m == max(c_fp, c_fn)

    rng = np.random.default_rng(c_fp)
    for _ in range(300):
        q_star, q_hat = rng.uniform(size=2)
        res = regret_decomposition(loss, [1 - q_star, q_star], [1 - q_hat, q_hat], int(rng.integers(2)))
        assert -ATOL <= res["r_total_norm"] <= 1 + ATOL
        assert -ATOL <= res["r_belief_norm"] <= 1 + ATOL
        assert -1 - ATOL <= res["r_opt_norm"] <= 1 + ATOL

    # The costlier mistake under a certain state reaches the bounds 1 and -1 (with a zero cost the belief-implied
    # action under a certain wrong belief is tied, so only check positive costs).
    if min(c_fp, c_fn) == 0:
        return
    if c_fn >= c_fp:
        sure, wrong_belief, bad, good = [0.0, 1.0], [1.0, 0.0], 0, 1
    else:
        sure, wrong_belief, bad, good = [1.0, 0.0], [0.0, 1.0], 1, 0
    assert regret_decomposition(loss, sure, sure, bad)["r_total_norm"] == pytest.approx(1.0)
    assert regret_decomposition(loss, sure, wrong_belief, bad)["r_belief_norm"] == pytest.approx(1.0)
    assert regret_decomposition(loss, sure, wrong_belief, good)["r_opt_norm"] == pytest.approx(-1.0)


@pytest.mark.parametrize("c_fp", range(1, 10))
def test_threshold_loss_switch_point(c_fp):
    loss = threshold_loss(c_fp, 10 - c_fp)
    tau = c_fp / 10
    np.testing.assert_array_equal(optimal_actions(loss, [1 - (tau - 0.01), tau - 0.01]), [0])
    np.testing.assert_array_equal(optimal_actions(loss, [1 - (tau + 0.01), tau + 0.01]), [1])


def test_ties_average_over_belief_implied_actions():
    loss = zero_one_loss(3)
    p_hat = np.array([0.4, 0.4, 0.2])
    res = regret_decomposition(loss, P_STAR, p_hat, C)
    assert res["a_p"] == [A, B]
    _check(res, 0.5, (0.4 + 0.7) / 2 - 0.4, 0.9 - (0.4 + 0.7) / 2)

    uniform = np.full(3, 1 / 3)
    res = regret_decomposition(loss, P_STAR, uniform, A)
    assert res["a_p"] == [A, B, C]
    _check(res, 0.0, (0.4 + 0.7 + 0.9) / 3 - 0.4, 0.4 - (0.4 + 0.7 + 0.9) / 3)

    # A gap far above BELIEF_TIE_ATOL is not a tie.
    res = regret_decomposition(loss, P_STAR, [0.4 + 1e-9, 0.4 - 1e-9, 0.2], C)
    assert res["a_p"] == [A]
    _check(res, 0.5, 0.0, 0.5)


def test_ties_in_optimal_action_do_not_matter():
    loss = zero_one_loss(3)
    p_star = np.array([0.4, 0.4, 0.2])
    assert regret_decomposition(loss, p_star, p_star, A)["a_star"] == [A, B]
    for action in (A, B):
        _check(regret_decomposition(loss, p_star, p_star, action), 0.0, 0.0, 0.0)


def test_p_hat_equal_p_star_gives_zeros():
    rng = np.random.default_rng(1)
    for _ in range(200):
        k = int(rng.integers(2, 6))
        loss = rng.uniform(0, 3, size=(k, k))
        p = rng.dirichlet(np.ones(k))
        a_star = int(optimal_actions(loss, p)[0])
        res = regret_decomposition(loss, p, p, a_star)
        _check(res, 0.0, 0.0, 0.0)
        assert belief_mse(p, p) == 0.0
        assert kl_divergence(p, p) == pytest.approx(0.0, abs=ATOL)


def test_kl_divergence():
    expected = 0.6 * math.log(3) + 0.3 * math.log(0.6) + 0.1 * math.log(1 / 3)
    assert kl_divergence(P_STAR, P_HAT) == pytest.approx(expected, abs=ATOL)
    assert kl_divergence([1.0, 0.0], [0.5, 0.5]) == pytest.approx(math.log(2), abs=ATOL)
    clipped = 0.5 * math.log(0.5) + 0.5 * math.log(0.5 / config.KL_CLIP_EPS)
    assert kl_divergence([0.5, 0.5], [1.0, 0.0]) == pytest.approx(clipped, abs=ATOL)


def test_belief_mse_binary_matches_paper():
    q_star, q_hat = 0.3, 0.75
    assert belief_mse([1 - q_hat, q_hat], [1 - q_star, q_star]) == pytest.approx((q_hat - q_star) ** 2, abs=ATOL)


@pytest.mark.parametrize(
    "p_hat, match",
    [
        ([0.5, 0.6, -0.1], "non-negative"),
        ([0.2, 0.5, 0.2], "sum to 1"),
        ([0.5, 0.5], "shape"),
        ([[0.2, 0.5, 0.3]], "shape"),
        ([np.nan, 0.5, 0.5], "finite"),
    ],
)
def test_invalid_beliefs_raise(p_hat, match):
    with pytest.raises(ValueError, match=match):
        regret_decomposition(zero_one_loss(3), P_STAR, p_hat, A)
    with pytest.raises(ValueError, match=match):
        regret_decomposition(zero_one_loss(3), p_hat, P_STAR, A)


def test_sum_tolerance():
    loss = zero_one_loss(2)
    regret_decomposition(loss, [0.5, 0.5 + 0.5 * config.PROB_SUM_ATOL], [0.5, 0.5], 0)
    with pytest.raises(ValueError, match="sum to 1"):
        regret_decomposition(loss, [0.5, 0.5 + 2 * config.PROB_SUM_ATOL], [0.5, 0.5], 0)


@pytest.mark.parametrize("action, match", [(-1, "in 0..2"), (3, "in 0..2"), (1.0, "integer"), (True, "integer"), (None, "integer")])
def test_invalid_action_raises(action, match):
    with pytest.raises(ValueError, match=match):
        regret_decomposition(zero_one_loss(3), P_STAR, P_HAT, action)


def test_numpy_integer_action_accepted():
    _check(regret_decomposition(zero_one_loss(3), P_STAR, P_HAT, np.int64(C)), 0.5, 0.3, 0.2)


def test_invalid_loss_and_constructors_raise():
    with pytest.raises(ValueError, match="shape"):
        expected_losses(np.ones(3), P_STAR)
    with pytest.raises(ValueError, match="finite"):
        expected_losses(np.array([[0.0, np.inf, 1.0]]), P_STAR)
    with pytest.raises(ValueError, match="M\\(loss\\) = 0"):
        regret_normalizer(np.ones((3, 3)))
    with pytest.raises(ValueError, match="M\\(loss\\) = 0"):
        regret_decomposition(threshold_loss(0, 0), [0.5, 0.5], [0.5, 0.5], 0)
    for k in (0, 1, 2.0, True):
        with pytest.raises(ValueError, match="k must be"):
            zero_one_loss(k)
    with pytest.raises(ValueError, match="c_fp"):
        threshold_loss(-1, 5)
    with pytest.raises(ValueError, match="c_fn"):
        threshold_loss(5, np.nan)


def test_batch_matches_single_and_excludes_failed_records():
    loss = zero_one_loss(3)
    p_star = np.array([P_STAR, P_STAR, P_STAR, P_STAR, P_STAR])
    p_hat = [P_HAT, None, P_HAT, P_STAR, P_HAT]
    actions = [C, A, None, C, A]
    out = regret_decomposition_batch(loss, p_star, p_hat, actions)
    np.testing.assert_array_equal(out["included"], [True, False, False, True, True])
    assert out["n_included"] == 3 and out["n_excluded"] == 2
    for i in (0, 3, 4):
        single = regret_decomposition(loss, p_star[i], p_hat[i], actions[i])
        for key in ("r_total", "r_belief", "r_opt", "r_total_norm", "r_belief_norm", "r_opt_norm"):
            assert out[key][i] == single[key]
    for key in ("r_total", "r_belief", "r_opt"):
        assert np.all(np.isnan(out[key][[1, 2]]))
    np.testing.assert_allclose(out["r_opt"][[0, 3, 4]], [0.2, 0.5, -0.3], atol=ATOL)


def test_batch_validation():
    loss = zero_one_loss(3)
    with pytest.raises(ValueError, match="same length"):
        regret_decomposition_batch(loss, np.array([P_STAR]), [P_HAT, P_HAT], [A])
    with pytest.raises(ValueError, match="shape"):
        regret_decomposition_batch(loss, P_STAR, [P_HAT], [A])
    with pytest.raises(ValueError, match="policy"):
        regret_decomposition_batch(loss, np.array([P_STAR]), [P_HAT], [A], policy="zero")
    with pytest.raises(ValueError, match="case 1: .*sum to 1"):
        regret_decomposition_batch(loss, np.array([P_STAR, P_STAR]), [P_HAT, [0.2, 0.2, 0.2]], [A, A])
