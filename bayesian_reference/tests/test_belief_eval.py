"""Tests for bayes_ref.belief_eval, bayes_ref.flight_beliefs and scripts/evaluate_beliefs.py.

Synthetic data only, except the needs_data regression against the real eval files (skipped without ./data).
"""

import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from bayes_ref import config
from bayes_ref.assistant import BayesianAssistant
from bayes_ref.belief_eval import (
    BELIEF_INVALID,
    BELIEF_OK,
    BELIEF_RENORMALIZED,
    evaluate_cases,
    mean_se_over_users,
    parse_belief,
)
from bayes_ref.belief_metrics import regret_decomposition, regret_decomposition_batch, zero_one_loss
from bayes_ref.choice import rewards_int, sample_option_set, tied_best, user_choice
from bayes_ref.data_io import load_eval_interactions, load_heldout
from bayes_ref.evaluate import (
    bayesian_factory,
    candidate_sets,
    evaluate_predictions,
    expected_success,
    heldout_labels,
    read_predictions,
    success_rate_curve,
    write_predictions,
)
from bayes_ref.flight_beliefs import FlightPosteriorPredictive, evaluate_belief_file, read_belief_predictions
from bayes_ref.world import build_theta
from tests.test_compare import _synthetic_world, _write_world

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_beliefs  # noqa: E402

INTERACTION = ROOT / config.EVAL_INTERACTION_PATH
HELDOUT = ROOT / config.EVAL_HELDOUT_PATH
needs_data = pytest.mark.skipif(
    not (INTERACTION.exists() and HELDOUT.exists()), reason=f"missing {INTERACTION} or {HELDOUT}"
)

USERS = [0, 1, 5, 9]
N_OBS = (0, 1, 5)
SETS = [0, 2, 3, 7]
SHAPE = (len(USERS), len(N_OBS), len(SETS))
K = config.N_OPTIONS_PER_SET
ATOL = 1e-12


@pytest.fixture(scope="module")
def world():
    return _synthetic_world()


@pytest.fixture(scope="module")
def world_files(world, tmp_path_factory):
    return _write_world(*world, tmp_path_factory.mktemp("belief_world"))


@pytest.fixture(scope="module")
def fpp(world):
    return FlightPosteriorPredictive(*world)


@pytest.fixture(scope="module")
def sub_p_star(fpp):
    return np.array([[[fpp.p_star(u, n, s) for s in SETS] for n in N_OBS] for u in USERS])  # (U', R', S', K)


def _cases():
    return [(u, n, s) for u in USERS for n in N_OBS for s in SETS]


def _write(path: Path, records: list[dict]) -> Path:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return path


def _records(p_star: np.ndarray, recs: np.ndarray) -> list[dict]:
    """One record per subset cell with belief = p* and the given recs (U', R', S')."""
    out = []
    for a, u in enumerate(USERS):
        for i, n in enumerate(N_OBS):
            for b, s in enumerate(SETS):
                out.append({"user": u, "n_obs": n, "set": s, "rec": int(recs[a, i, b]),
                            "belief": p_star[a, i, b].tolist()})
    return out


# ---------------------------------------------------------------- constants


def test_config_constants():
    assert config.RENORMALIZE_SUM_TOL == 0.05
    assert config.PROB_SUM_ATOL < config.RENORMALIZE_SUM_TOL
    assert config.FAILED_RECORD_REGRET_POLICIES == ("exclude", "chance")
    assert config.FAILED_RECORD_REGRET_POLICY == "exclude"


# ---------------------------------------------------------------- p*


def test_p_star_sums_to_one_and_is_exact(world, fpp):
    interaction, heldout = world
    for u in USERS:
        for n in config.EVAL_OBS_ROUNDS:
            w = fpp.weights(u, n)
            for s in range(0, config.N_FRESH_SETS, 9):
                num = fpp.numerators(u, n, s)
                assert num.dtype == np.int64 and np.all(num >= 0)
                assert int(num.sum()) == config.WEIGHT_SCALE * int(w.sum())
                p = fpp.p_star(u, n, s)
                assert p.dtype == np.float64 and p.shape == (K,)
                assert np.all(p >= 0) and p.sum() == pytest.approx(1.0, abs=1e-15)


def test_p_star_matches_brute_force(world, fpp):
    """Independent loop over thetas with Fractions: posterior weight times 1/|best| for each best option."""
    interaction, heldout = world
    theta = build_theta()
    for u, n, s in [(0, 0, 0), (1, 1, 3), (5, 3, 7), (9, 5, 2), (9, 2, 99)]:
        assistant = BayesianAssistant(config.TIE_RULE_LIKELIHOOD, theta)
        for j in range(n):
            assistant.update(interaction["options"][u, j], int(interaction["user_idx"][u, j]))
        w = assistant.weights
        num = [Fraction(0)] * K
        for t in range(len(theta)):
            if w[t] == 0:
                continue
            best = tied_best(rewards_int(heldout["options"][s], theta[t]))
            for k in best:
                num[k] += Fraction(int(w[t]), len(best))
        total = sum(num)
        expected = np.array([float(x / total) for x in num])
        np.testing.assert_array_equal(fpp.p_star(u, n, s), expected)


def test_p_star_cache_and_cases(world, fpp, sub_p_star):
    np.testing.assert_array_equal(fpp.p_star_cases(_cases()), sub_p_star.reshape(-1, K))
    assert fpp.weights(5, 1) is fpp.weights(5, 1)
    assert not fpp.weights(5, 1).flags.writeable and not fpp.choice_weights(2).flags.writeable
    # A fresh instance computes only what is asked for.
    fresh = FlightPosteriorPredictive(*world)
    fresh.p_star_cases([(3, 2, 4), (3, 2, 5)])
    assert set(fresh._weights) == {(3, 2)} and set(fresh._choice) == {4, 5}


def test_p_star_at_n_obs_0_is_the_prior_predictive(world, fpp):
    interaction, heldout = world
    theta = build_theta()
    for s in range(5):
        p = fpp.p_star(0, 0, s)
        np.testing.assert_array_equal(p, fpp.p_star(7, 0, s))  # same for every user
        oracle = np.zeros(K)
        for t in theta:
            best = tied_best(rewards_int(heldout["options"][s], t))
            oracle[best] += 1 / len(best)
        np.testing.assert_allclose(p, oracle / len(theta), atol=ATOL)


def test_argmax_p_star_equals_assistant_with_concentrated_posterior(world):
    """With the posterior on a single theta (the user's own), argmax p* (with ties) is the assistant's candidate set.

    With the full prior the two need not agree: the assistant ranks options by the posterior-mean reward, p* by
    the probability of being picked (see test_argmax_p_star_vs_bayesian_reference_real).
    """
    interaction, heldout = world
    theta = build_theta()
    n_ties = 0
    for u in range(0, config.N_USERS_EXPECTED, 25):
        fpp = FlightPosteriorPredictive(interaction, heldout)
        fpp.Theta = theta[[u]]
        assistant = BayesianAssistant(config.TIE_RULE_LIKELIHOOD, theta[[u]])
        for n in (0, 5):
            for s in range(config.N_FRESH_SETS):
                p = fpp.p_star(u, n, s)
                argmax = np.flatnonzero(p == p.max())
                np.testing.assert_array_equal(argmax, assistant.candidates(heldout["options"][s]))
                np.testing.assert_allclose(p[argmax], 1 / len(argmax), atol=ATOL)
                n_ties += len(argmax) > 1
    assert n_ties > 0  # the 1/k tie rule was exercised


# ---------------------------------------------------------------- library: regrets of reference models


def _random_p_star(rng, n, k):
    p = rng.dirichlet(np.ones(k), size=n)
    p[: n // 4] = np.round(p[: n // 4] * 4) / 4  # some exact ties
    return p / p.sum(axis=1, keepdims=True)


@pytest.mark.parametrize("k", [2, 3, 5])
def test_bayesian_model_has_zero_regrets(k):
    p_star = _random_p_star(np.random.default_rng(k), 200, k)
    actions = [int(np.argmax(p)) for p in p_star]
    res = evaluate_cases(p_star, list(p_star), actions, zero_one_loss(k))
    for key in ("r_total", "r_belief", "r_opt", "r_total_norm", "r_belief_norm", "r_opt_norm"):
        np.testing.assert_allclose(res[key], 0.0, atol=ATOL)
    np.testing.assert_allclose(res["belief_mse"], 0.0, atol=ATOL)
    np.testing.assert_allclose(res["kl_divergence"], 0.0, atol=ATOL)
    assert res["n_failed"] == res["n_excluded"] == 0 and res["included"].all()


@pytest.mark.parametrize("k", [2, 3, 5])
def test_correct_belief_random_action(k):
    rng = np.random.default_rng(10 + k)
    p_star = _random_p_star(rng, 300, k)
    actions = [int(a) for a in rng.integers(0, k, size=len(p_star))]
    res = evaluate_cases(p_star, list(p_star), actions, zero_one_loss(k))
    np.testing.assert_allclose(res["r_belief_norm"], 0.0, atol=ATOL)
    np.testing.assert_allclose(res["r_opt_norm"], res["r_total_norm"], atol=ATOL)
    assert res["r_total_norm"].mean() > 0.05
    expected = np.array([p.max() - p[a] for p, a in zip(p_star, actions)])  # zero-one loss: L(a, p) = 1 - p[a]
    np.testing.assert_allclose(res["r_total_norm"], expected, atol=ATOL)


@pytest.mark.parametrize("k", [2, 3, 5])
def test_uniform_belief_belief_regret_equals_total(k):
    """A uniform belief implies a uniformly random action (all actions tied), so R_belief = E_a[R_total], R_opt -> 0."""
    p_star = _random_p_star(np.random.default_rng(20 + k), 100, k)
    uniform = np.full(k, 1 / k)
    n = len(p_star)
    rep = np.repeat(p_star, k, axis=0)  # every case once with every action
    res = evaluate_cases(rep, [uniform] * (n * k), [a for _ in range(n) for a in range(k)], zero_one_loss(k))
    r_total = res["r_total_norm"].reshape(n, k).mean(axis=1)
    r_belief = res["r_belief_norm"].reshape(n, k)
    np.testing.assert_allclose(r_belief, np.broadcast_to(r_belief[:, :1], r_belief.shape), atol=ATOL)
    np.testing.assert_allclose(r_belief[:, 0], r_total, atol=ATOL)
    np.testing.assert_allclose(res["r_opt_norm"].reshape(n, k).mean(axis=1), 0.0, atol=ATOL)
    np.testing.assert_allclose(r_total, p_star.max(axis=1) - 1 / k, atol=ATOL)


def test_failed_policies():
    loss = zero_one_loss(3)
    p_star = np.array([[0.6, 0.3, 0.1], [0.5, 0.25, 0.25], [0.2, 0.2, 0.6], [1.0, 0.0, 0.0]])
    beliefs = [np.array([0.2, 0.5, 0.3]), None, p_star[2], np.array([0.0, 1.0, 0.0])]
    actions = [2, 0, None, None]
    ex = evaluate_cases(p_star, beliefs, actions, loss, policy="exclude")
    ch = evaluate_cases(p_star, beliefs, actions, loss, policy="chance")
    np.testing.assert_array_equal(ex["failed"], [False, True, True, True])
    np.testing.assert_array_equal(ch["failed"], ex["failed"])
    assert (ex["n_failed"], ex["n_excluded"]) == (3, 3) and (ch["n_failed"], ch["n_excluded"]) == (3, 0)
    assert np.all(np.isnan(ex["r_total_norm"][1:])) and np.all(np.isnan(ex["belief_mse"][1:]))
    for key in ("r_total_norm", "r_belief_norm", "r_opt_norm", "belief_mse", "kl_divergence"):
        assert ex[key][0] == ch[key][0]
    uniform = np.full(3, 1 / 3)
    for i in (1, 2, 3):
        exp_total = p_star[i].max() - 1 / 3  # expected regret of a uniformly random action
        assert ch["r_total_norm"][i] == pytest.approx(exp_total, abs=ATOL)
        assert ch["r_belief_norm"][i] == pytest.approx(exp_total, abs=ATOL)
        assert ch["r_opt_norm"][i] == pytest.approx(0.0, abs=ATOL)
        assert ch["belief_mse"][i] == pytest.approx(np.mean((uniform - p_star[i]) ** 2), abs=ATOL)
    with pytest.raises(ValueError, match="policy"):
        evaluate_cases(p_star, beliefs, actions, loss, policy="zero")


def test_batch_chance_with_non_zero_one_loss():
    loss = np.array([[0.0, 4.0], [1.0, 0.0], [2.0, 2.0]])  # 3 actions, 2 states
    p_star = np.array([[0.3, 0.7]])
    out = regret_decomposition_batch(loss, p_star, [None], [1], policy="chance")
    singles = [regret_decomposition(loss, p_star[0], [0.5, 0.5], a) for a in range(3)]
    for key in ("r_total", "r_belief", "r_opt", "r_total_norm"):
        assert out[key][0] == pytest.approx(np.mean([s[key] for s in singles]), abs=ATOL)
    assert out["r_total"][0] == pytest.approx(out["r_belief"][0] + out["r_opt"][0], abs=ATOL)
    assert out["n_failed"] == 1 and out["n_excluded"] == 0 and out["included"][0]


def test_mean_se_over_users():
    values = np.random.default_rng(3).uniform(size=(7, 3, 5))
    got = mean_se_over_users(values)
    ref = success_rate_curve(values)
    np.testing.assert_allclose(got["mean"], ref["mean"], atol=ATOL)
    np.testing.assert_allclose(got["se"], ref["se"], atol=ATOL)
    np.testing.assert_array_equal(got["n_users"], [7, 7, 7])

    values[0, 0, :2] = np.nan  # user 0 keeps 3 cases
    values[1, 0, :] = np.nan  # user 1 has none, it is left out
    got = mean_se_over_users(values)
    per_user = [values[0, 0, 2:].mean()] + [values[u, 0].mean() for u in range(2, 7)]
    assert got["mean"][0] == pytest.approx(np.mean(per_user), abs=ATOL)
    assert got["se"][0] == pytest.approx(np.std(per_user, ddof=config.SE_DDOF) / math.sqrt(6), abs=ATOL)
    assert got["n_users"][0] == 6
    one = mean_se_over_users(values[:1])
    assert np.all(np.isnan(one["se"])) and np.all(np.isfinite(one["mean"]))


# ---------------------------------------------------------------- belief parsing


@pytest.mark.parametrize(
    "values, status, expected",
    [
        ([0.2, 0.3, 0.5], BELIEF_OK, [0.2, 0.3, 0.5]),
        ([1, 0, 0], BELIEF_OK, [1.0, 0.0, 0.0]),
        ([0.2, 0.3, 0.5 + 0.9 * config.PROB_SUM_ATOL], BELIEF_OK, [0.2, 0.3, 0.5 + 0.9 * config.PROB_SUM_ATOL]),
        ([0.2, 0.3, 0.52], BELIEF_RENORMALIZED, [0.2 / 1.02, 0.3 / 1.02, 0.52 / 1.02]),
        ([0.3, 0.3, 0.36], BELIEF_RENORMALIZED, [0.3 / 0.96, 0.3 / 0.96, 0.36 / 0.96]),
        ([0.2, 0.3, 0.56], BELIEF_INVALID, None),
        ([20, 30, 50], BELIEF_INVALID, None),  # percentages
        ([0.6, 0.5, -0.1], BELIEF_INVALID, None),
        ([0.5, 0.5], BELIEF_INVALID, None),
        ([0.25, 0.25, 0.25, 0.25], BELIEF_INVALID, None),
        ([0.5, float("nan"), 0.5], BELIEF_INVALID, None),
        ([0.5, True, 0.5], BELIEF_INVALID, None),
        (["0.5", 0.25, 0.25], BELIEF_INVALID, None),
        (0.5, BELIEF_INVALID, None),
    ],
)
def test_parse_belief(values, status, expected):
    p, got = parse_belief(values, 3)
    assert got == status
    if expected is None:
        assert p is None
    else:
        np.testing.assert_allclose(p, expected, atol=ATOL)
        if status == BELIEF_RENORMALIZED:
            assert p.sum() == pytest.approx(1.0, abs=1e-15)


def test_parse_belief_any_k():
    p, status = parse_belief(np.full(7, 1 / 7), 7)
    assert status == BELIEF_OK and p.shape == (7,)


# ---------------------------------------------------------------- file parsing


def test_read_file_without_belief_matches_read_predictions(world, tmp_path):
    recs = np.random.default_rng(1).integers(0, K, size=SHAPE)
    path = tmp_path / "plain.jsonl"
    write_predictions(recs, path, USERS, N_OBS, SETS)
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    lines[3] = '{"user": 0, "n_obs": 0, "set": 7, "rec": null}\n'
    path.write_text("".join(lines), encoding="utf-8")
    old_recs, old_failed = read_predictions(path, USERS, N_OBS, SETS, return_failed=True)
    new = read_belief_predictions(path, USERS, N_OBS, SETS)
    np.testing.assert_array_equal(new["recs"], old_recs)
    np.testing.assert_array_equal(new["rec_null"], old_failed)
    assert np.all(new["belief_status"] == "null") and new["failed"].all() and not new["truncated"].any()

    ev_old = evaluate_predictions(path, *world, users=USERS, n_obs=N_OBS, sets=SETS)
    ev_new = evaluate_belief_file(path, *world, users=USERS, n_obs=N_OBS, sets=SETS)
    np.testing.assert_array_equal(ev_new["accuracy"]["mean"], ev_old["success"]["mean"])
    np.testing.assert_array_equal(ev_new["accuracy"]["se"], ev_old["success"]["se"])
    assert ev_new["totals"]["n_failed"] == ev_new["totals"]["n_excluded"] == np.prod(SHAPE)
    assert np.all(np.isnan(ev_new["r_total_norm"]["mean"]))


def test_read_belief_records(sub_p_star, tmp_path):
    recs = np.argmax(sub_p_star, axis=-1)
    records = _records(sub_p_star, recs)
    records[0]["belief"] = None  # null belief
    records[1]["rec"] = None  # null rec, valid belief
    records[2]["belief"] = [0.2, 0.3, 0.5 + 0.5 * config.PROB_SUM_ATOL]  # within PROB_SUM_ATOL
    records[3]["belief"] = [0.2, 0.3, 0.53]  # renormalized
    records[4]["belief"] = [20, 30, 50]  # invalid: percentages
    records[5]["belief"] = [0.5, 0.5]  # invalid: wrong length
    records[6]["belief"] = [0.7, 0.4, -0.1]  # invalid: negative
    del records[7]["belief"]  # no belief key
    records[8]["truncated"] = True
    records[9]["truncated"] = False
    path = _write(tmp_path / "beliefs.jsonl", records[::-1])  # order does not matter
    out = read_belief_predictions(path, USERS, N_OBS, SETS)

    flat = {key: out[key].ravel() for key in ("recs", "rec_null", "beliefs", "belief_status", "truncated", "failed")}
    assert list(flat["belief_status"][:10]) == ["null", "ok", "ok", "renormalized", "invalid", "invalid", "invalid",
                                               "null", "ok", "ok"]
    assert list(flat["failed"][:10]) == [True, True, False, False, True, True, True, True, False, False]
    assert flat["rec_null"][1] and flat["recs"][1] == -1 and not flat["rec_null"][0]
    np.testing.assert_array_equal(flat["beliefs"][2], records[2]["belief"])
    np.testing.assert_allclose(flat["beliefs"][3], np.array([0.2, 0.3, 0.53]) / 1.03, atol=ATOL)
    assert flat["truncated"][8] and not flat["truncated"][9] and flat["truncated"].sum() == 1
    np.testing.assert_array_equal(flat["recs"][10:], recs.ravel()[10:])
    for i in range(10, len(records)):
        np.testing.assert_array_equal(flat["beliefs"][i], sub_p_star.reshape(-1, K)[i])
    assert out["users"] == tuple(USERS) and out["n_obs"] == N_OBS and out["sets"] == tuple(SETS)


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda r: r.pop(), r"missing: 1 record\(s\)"),
        (lambda r: r.append({"user": 2, "n_obs": 0, "set": 0, "rec": 0}), "outside declared subset"),
        (lambda r: r.append({"user": 0, "n_obs": 2, "set": 0, "rec": 0}), "outside declared subset"),
        (lambda r: r.append(dict(r[0])), "duplicate"),
        (lambda r: r[0].update(confidence=0.9), "wrong keys"),
        (lambda r: r[0].pop("rec"), "wrong keys"),
        (lambda r: r[0].update(belief="0.2, 0.3, 0.5"), "wrong types"),
        (lambda r: r[0].update(belief=["0.2", 0.3, 0.5]), "wrong types"),
        (lambda r: r[0].update(truncated=1), "wrong types"),
        (lambda r: r[0].update(rec=3), "rec out of range"),
    ],
)
def test_read_belief_file_errors(sub_p_star, tmp_path, mutate, match):
    records = _records(sub_p_star, np.zeros(SHAPE, dtype=np.int64))
    mutate(records)
    path = _write(tmp_path / "bad.jsonl", records)
    with pytest.raises(ValueError, match=match):
        read_belief_predictions(path, USERS, N_OBS, SETS)


def test_explicit_subset_enforced(sub_p_star, tmp_path):
    path = _write(tmp_path / "sub.jsonl", _records(sub_p_star, np.zeros(SHAPE, dtype=np.int64)))
    with pytest.raises(ValueError, match="records expected"):
        read_belief_predictions(path)  # the default is the full file, the subset is never inferred
    with pytest.raises(ValueError, match="outside declared subset"):
        read_belief_predictions(path, USERS[:2], N_OBS, SETS)
    with pytest.raises(ValueError, match="missing"):
        read_belief_predictions(path, USERS, (0, 1, 2, 5), SETS)
    with pytest.raises(ValueError, match="sorted"):
        read_belief_predictions(path, USERS[::-1], N_OBS, SETS)


# ---------------------------------------------------------------- evaluate_belief_file


def test_evaluate_belief_file_bayesian_model(world, sub_p_star, tmp_path):
    recs = np.argmax(sub_p_star, axis=-1)
    path = _write(tmp_path / "bayes.jsonl", _records(sub_p_star, recs))
    for policy in config.FAILED_RECORD_REGRET_POLICIES:
        ev = evaluate_belief_file(path, *world, users=USERS, n_obs=N_OBS, sets=SETS, policy=policy)
        for key in ("r_total_norm", "r_belief_norm", "r_opt_norm", "belief_mse", "kl_divergence"):
            np.testing.assert_allclose(ev[key]["mean"], 0.0, atol=ATOL)
        assert ev["totals"]["n_failed"] == ev["totals"]["n_excluded"] == ev["totals"]["n_renormalized"] == 0
        np.testing.assert_array_equal(ev["per_case"]["p_star"], sub_p_star)


def test_evaluate_belief_file_matches_library(world, sub_p_star, tmp_path):
    rng = np.random.default_rng(4)
    recs = rng.integers(0, K, size=SHAPE)
    records = _records(sub_p_star, recs)
    for i, rec in enumerate(records):
        rec["belief"] = rng.dirichlet(np.ones(K)).tolist()
        if i % 7 == 0:
            rec["rec"] = None
        if i % 11 == 0:
            rec["belief"] = None
    records[1]["belief"] = [0.5, 0.5, 0.02]
    path = _write(tmp_path / "mixed.jsonl", records)
    labels = heldout_labels(*world)[np.ix_(USERS, SETS)]
    for policy in config.FAILED_RECORD_REGRET_POLICIES:
        ev = evaluate_belief_file(path, *world, users=USERS, n_obs=N_OBS, sets=SETS, policy=policy)
        pred = read_belief_predictions(path, USERS, N_OBS, SETS)
        actions = [rec["rec"] for rec in records]
        lib = evaluate_cases(sub_p_star.reshape(-1, K), list(pred["beliefs"].ravel()), actions, zero_one_loss(K), policy)
        for key in ("r_total_norm", "r_belief_norm", "r_opt_norm", "belief_mse", "kl_divergence"):
            exp = mean_se_over_users(lib[key].reshape(SHAPE))
            np.testing.assert_array_equal(ev[key]["mean"], exp["mean"])
            np.testing.assert_array_equal(ev[key]["se"], exp["se"])
        n_failed = sum(r["rec"] is None or r["belief"] is None for r in records)
        assert ev["totals"]["n_failed"] == n_failed
        assert ev["totals"]["n_excluded"] == (n_failed if policy == "exclude" else 0)
        assert ev["totals"]["n_renormalized"] == 1
        assert ev["totals"]["n_rec_null"] == sum(r["rec"] is None for r in records)
        assert sum(ev["counts"]["n_cases"]) == len(records)
        hit = np.array([r["rec"] is not None and r["rec"] == labels[USERS.index(r["user"]), SETS.index(r["set"])]
                        for r in records], dtype=float).reshape(SHAPE)
        np.testing.assert_allclose(ev["accuracy"]["mean"], hit.mean(axis=2).mean(axis=0), atol=ATOL)


# ---------------------------------------------------------------- CLI


def _cli_file(sub_p_star, tmp_path) -> tuple[Path, list[dict]]:
    records = _records(sub_p_star, np.argmax(sub_p_star, axis=-1))
    records[0]["rec"] = None
    records[1]["belief"] = None
    records[2]["belief"] = [0.9, 0.9, 0.9]  # invalid
    records[3]["belief"] = (np.array(records[3]["belief"]) * 1.03).tolist()  # renormalized back to p*
    records[4]["truncated"] = True
    return _write(tmp_path / "cli.jsonl", records), records


@pytest.mark.parametrize("policy", config.FAILED_RECORD_REGRET_POLICIES)
def test_cli_end_to_end(world_files, sub_p_star, tmp_path, capsys, policy):
    inter, held = world_files
    path, records = _cli_file(sub_p_star, tmp_path)
    out_json = tmp_path / f"out_{policy}.json"
    argv = [str(path), "--users", "0-1,5,9", "--n-obs", "0,1,5", "--sets", "0,2-3,7", "--failed-policy", policy,
            "--out-json", str(out_json), "--interaction", str(inter), "--heldout", str(held)]
    assert evaluate_beliefs.main(argv) == 0
    text = capsys.readouterr().out
    assert "not accuracy" in text and f"failed policy: {policy}" in text
    res = json.loads(out_json.read_text(encoding="utf-8"))
    assert res["n_obs"] == [0, 1, 5] and res["policy"] == policy and "per_case" not in res
    t = res["totals"]
    assert (t["n_failed"], t["n_rec_null"], t["n_belief_null"], t["n_belief_invalid"]) == (3, 1, 1, 1)
    assert t["n_renormalized"] == 1 and t["n_truncated"] == 1
    assert t["n_excluded"] == (3 if policy == "exclude" else 0)
    assert res["counts"]["n_failed"] == [3, 0, 0]  # the first records are all at user 0, n_obs 0
    # The remaining records are the Bayesian model: zero regret where nothing failed.
    for key in ("r_total_norm", "r_belief_norm", "r_opt_norm"):
        assert res[key]["mean"][1] == pytest.approx(0.0, abs=ATOL)
        assert res[key]["mean"][2] == pytest.approx(0.0, abs=ATOL)
    if policy == "exclude":
        assert res["r_total_norm"]["mean"][0] == pytest.approx(0.0, abs=ATOL)
    else:
        # User 0 at n_obs 0: 3 chance records out of 4 sets, each with regret max p* - 1/3.
        p0 = sub_p_star[0, 0, :3]
        user0 = np.sum(p0.max(axis=1) - 1 / 3) / len(SETS)
        assert res["r_total_norm"]["mean"][0] == pytest.approx(user0 / len(USERS), abs=ATOL)
        assert res["r_total_norm"]["mean"][0] > 0


def test_cli_errors(world_files, sub_p_star, tmp_path, capsys):
    inter, held = world_files
    path, _ = _cli_file(sub_p_star, tmp_path)
    base = ["--interaction", str(inter), "--heldout", str(held)]
    assert evaluate_beliefs.main([str(path), *base]) == 1  # default subset = full file
    assert "missing" in capsys.readouterr().err
    assert evaluate_beliefs.main([str(path), "--users", "0-x", *base]) == 1
    assert "--users: cannot parse" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        evaluate_beliefs.main([str(path), "--failed-policy", "zero", *base])


def test_readme_section():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    section = text.split("## Evaluating beliefs", 1)[1].split("\n## ", 1)[0]
    for phrase in ("Bayesian-optimal decisions under p*", "They are not accuracy", "**Independent format.**",
                   '"belief"', '"truncated"', "RENORMALIZE_SUM_TOL", "R_\\text{belief}", "--failed-policy"):
        assert phrase in section, phrase


# ---------------------------------------------------------------- real eval files (regression)


@needs_data
def test_argmax_p_star_vs_bayesian_reference_real():
    """p* on the real eval files: argmax p* is not the assistant's recommendation (posterior-mean reward).

    The assistant's expected accuracy reproduces the Bayesian reference curve (0.3333, 0.5686, 0.8081); recommending
    argmax p* is a different, more accurate policy. Its values below are a regression on our implementation.
    """
    interaction = load_eval_interactions(INTERACTION)
    heldout = load_heldout(HELDOUT)
    labels = heldout_labels(interaction, heldout)
    fpp = FlightPosteriorPredictive(interaction, heldout)
    cases = [(u, n, s) for u in range(config.N_USERS_EXPECTED) for n in config.EVAL_OBS_ROUNDS
             for s in range(config.N_FRESH_SETS)]
    p_star = fpp.p_star_cases(cases).reshape(config.N_USERS_EXPECTED, len(config.EVAL_OBS_ROUNDS), -1, K)
    assert np.all(p_star >= 0)
    np.testing.assert_allclose(p_star.sum(-1), 1.0, atol=1e-15)

    cands = candidate_sets(bayesian_factory, interaction, heldout)
    argmax = p_star == p_star.max(axis=-1, keepdims=True)
    same = (argmax == cands).all(-1).mean(axis=(0, 2))
    ref = success_rate_curve(expected_success(cands, labels))["mean"]
    acc = success_rate_curve(expected_success(argmax, labels))["mean"]
    exp_loss_rec = 1 - (p_star * cands).sum(-1) / cands.sum(-1)
    r_total_assistant = success_rate_curve(exp_loss_rec - (1 - p_star.max(-1)))["mean"]
    print(f"\n[p* real] argmax p* == assistant candidates: {same.round(4).tolist()}")
    print(f"[p* real] expected accuracy, assistant: {ref.round(4).tolist()}, argmax p*: {acc.round(4).tolist()}")
    print(f"[p* real] R_total of the assistant's recommendation under p*: {r_total_assistant.round(4).tolist()}")

    np.testing.assert_allclose(ref[[0, 1, 5]], [0.3333, 0.5686, 0.8081], atol=1e-4)
    assert same[0] == 0.0  # n_obs = 0: the assistant ties all options, p* is the non-uniform prior predictive
    np.testing.assert_allclose(same[1:], [0.9040, 0.9391, 0.9508, 0.9564, 0.9564], atol=1e-4)
    np.testing.assert_allclose(acc, [0.4077, 0.5765, 0.6734, 0.7358, 0.7820, 0.8117], atol=1e-4)
    assert np.all(acc >= ref)
    np.testing.assert_allclose(r_total_assistant, [0.0731, 0.0073, 0.0045, 0.0037, 0.0034, 0.0037], atol=1e-4)
