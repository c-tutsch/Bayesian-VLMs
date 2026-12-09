"""Global constants for the Bayesian Assistant reference module."""

# Number of flight features.
N_FEATURES = 4

# Feature names, in the canonical column order used throughout the module.
FEATURE_NAMES = ("departure_time", "duration", "stops", "price")

# Levels for departure_time, duration, price: np.linspace(0, 1, 11).
N_LEVELS_CONTINUOUS = 11

# Number of distinct values for the "stops" feature.
N_LEVELS_STOPS = 3

# Verified against Zenodo data: stops 0/1/2 map to 0.0/0.5/1.0.
STOPS_VALUES = (0.0, 0.5, 1.0)

# Possible per-feature preference weights theta.
THETA_VALUES = (-1.0, -0.5, 0.0, 0.5, 1.0)

# Number of simulated users: 5**4 - 1 (all theta combinations except all-zero).
N_USERS_EXPECTED = 624

# Number of flight options shown per round.
N_OPTIONS_PER_SET = 3

# Number of interaction rounds per user.
N_ROUNDS = 5

# Number of fresh held-out option sets used for evaluation.
N_FRESH_SETS = 100

# Default RNG seed.
DEFAULT_SEED = 0

# Best supported by replaying data/train/bayesian.jsonl (scripts/policy_check.py): 'exact' beats 'simple'
# by ~0.005 nats/turn; 'strict', 'first', 'last' produce impossible turns. Not proven (data is slightly
# sharper than our sampling model predicts).
TIE_RULE_LIKELIHOOD = "exact"
TIE_RULE_CHOICES = ("simple", "strict", "exact")

# lcm(1,2,3): lets the 'exact' tie rule keep integer weights (6, 3, 2 for k-way ties of 1, 2, 3).
WEIGHT_SCALE = 6

# Integer arithmetic: features in units of 0.1 (grid 0..10, stops 0/5/10), theta in units of 0.5 (-2..2).
# Integer reward = FEATURE_SCALE * THETA_SCALE * true reward = 20 * true reward.
FEATURE_SCALE = 10
THETA_SCALE = 2

# Approximate paper values for n_obs 0, 1 and 5 (read from figures); validation targets only.
# Intermediate rounds are not recorded here.
TARGET_ACCURACY = {0: 0.33, 1: 0.58, 5: 0.81}

# Numbers of observed interaction rounds after which the assistant is evaluated on the heldout sets.
EVAL_OBS_ROUNDS = (0, 1, 2, 3, 4, 5)

# Delta degrees of freedom of the std of per-user means in the standard error (1 = sample std).
# Not specified by the step description; 0 vs 1 changes the SE by a factor sqrt(624/623).
SE_DDOF = 1

# shift_diagnostics (a heuristic; it cannot prove alignment). A file is flagged "suspicious" if a shifted
# interpretation beats the file as-is by more than SHIFT_DIAG_MARGIN (absolute success), or if its success is
# below SHIFT_DIAG_MIN_SUCCESS at some n_obs >= 1. The four summary numbers pool the declared n_obs >=
# SHIFT_DIAG_MIN_N_OBS (all declared n_obs if none is), because at n_obs = 0 every interpretation scores ~1/3.
SHIFT_DIAG_MARGIN = 0.05
SHIFT_DIAG_MIN_SUCCESS = 0.30
SHIFT_DIAG_MIN_N_OBS = 1

# scripts/evaluate_file.py prints a WARNING if the fraction of "rec": null records exceeds this at any n_obs.
FAIL_RATE_WARN = 0.05

# scripts/compare_runs.py: deviation / SE is reported as NaN when SE <= this. Chosen by us, not from the paper:
# the Bayesian reference at n_obs = 0 is exactly 1/3 for every user, but its float SE is ~4e-17, not 0.
DEVIATION_SE_MIN = 1e-12

# Data locations, relative to the repository root (./data is gitignored).
DATA_DIR = "data"
EVAL_INTERACTION_PATH = "data/eval/interaction/flight.jsonl"
EVAL_HELDOUT_PATH = "data/eval/heldout/flight.json"
TRAIN_BAYESIAN_PATH = "data/train/bayesian.jsonl"
TRAIN_ORACLE_PATH = "data/train/oracle.jsonl"

# Raw-value grids behind the [0, 1] features, verified against the Zenodo text/numeric pairs.
# Departure time: 06:00 AM to 10:00 PM in 11 steps of 96 minutes.
DEPARTURE_MINUTES_START = 6 * 60
DEPARTURE_STEP_MIN = 96
# Duration: 30 min to 20 hr in 11 steps of 117 minutes.
DURATION_START_MIN = 30
DURATION_STEP_MIN = 117
# Price: $100 to $1000 in 11 steps of $90.
PRICE_START = 100
PRICE_STEP = 90

# bayes_ref/belief_metrics.py (regret decomposition of Sun et al., arXiv 2609.38005, section 3).
# Actions whose expected loss is within this absolute distance of the minimum count as tied. Chosen by us: the paper
# does not discuss ties. Tied belief-implied actions are averaged uniformly (expected loss under uniform tie-breaking).
BELIEF_TIE_ATOL = 1e-12
# A belief vector is accepted if |sum - 1| <= this. Chosen by us (not from the paper); entries must also be >= 0.
PROB_SUM_ATOL = 1e-6
# kl_divergence clips p_hat from below at this value so that a stated 0 gives a finite KL. Chosen by us; the paper
# reports no KL metric. The choice sets the cap on a single term: -log(1e-6) is about 13.8 nats.
KL_CLIP_EPS = 1e-6
# Records with a null action or a null (unusable) belief: "exclude" drops them from all three regrets, so the
# decomposition holds on the same cases, and they are counted separately. This is our choice, not the paper's;
# the paper does not say how failed answers enter the regrets.
# "chance" (chosen by us) keeps them as a uniformly random action with a uniform belief over the states. The random
# action enters as the expectation over the uniform action (the regrets averaged over all actions), not as a sample,
# so no rng is needed and the decomposition still holds exactly.
FAILED_RECORD_REGRET_POLICY = "exclude"
FAILED_RECORD_REGRET_POLICIES = ("exclude", "chance")

# bayes_ref/belief_eval.py: stated beliefs read from prediction files. Chosen by us, not from the paper.
# A belief with PROB_SUM_ATOL < |sum - 1| <= RENORMALIZE_SUM_TOL is divided by its sum and counted as renormalized.
# A larger deviation, a negative or non-finite entry or a wrong length makes the belief invalid and the record failed.
# Percentages (entries summing to 100) are invalid; they are not rescaled.
RENORMALIZE_SUM_TOL = 0.05
