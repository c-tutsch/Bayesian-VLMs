"""Exact identity of p* at n_obs = 0 on the real eval files (skipped without ./data).

The 624 interaction users are exactly the 624 reward vectors of the grid, and the prior is uniform over that grid,
so at n_obs = 0 p*[k] is the fraction of the 624 users who pick option k (a k-way tie split 1/k).
"""

from pathlib import Path

import numpy as np
import pytest

from bayes_ref import config
from bayes_ref.choice import rewards_int, tied_best
from bayes_ref.data_io import load_eval_interactions, load_heldout
from bayes_ref.flight_beliefs import FlightPosteriorPredictive
from bayes_ref.world import build_theta

ROOT = Path(__file__).resolve().parent.parent
INTERACTION = ROOT / config.EVAL_INTERACTION_PATH
HELDOUT = ROOT / config.EVAL_HELDOUT_PATH
needs_data = pytest.mark.skipif(
    not (INTERACTION.exists() and HELDOUT.exists()), reason=f"missing {INTERACTION} or {HELDOUT}"
)


@needs_data
def test_p_star_at_n_obs_0_equals_user_fractions():
    interaction = load_eval_interactions(INTERACTION)
    heldout = load_heldout(HELDOUT)
    users = {tuple(rf) for rf in interaction["reward_fn"].tolist()}
    assert len(users) == config.N_USERS_EXPECTED
    assert users == {tuple(t) for t in build_theta().tolist()}

    fpp = FlightPosteriorPredictive(interaction, heldout)
    for s in range(config.N_FRESH_SETS):
        options = heldout["options"][s]
        frac = np.zeros(config.N_OPTIONS_PER_SET)
        for theta in interaction["reward_fn"]:
            best = tied_best(rewards_int(options, theta))
            frac[best] += 1 / len(best)
        frac /= config.N_USERS_EXPECTED
        for u in (0, 311, 623):
            np.testing.assert_allclose(fpp.p_star(u, 0, s), frac, rtol=0, atol=1e-12)
