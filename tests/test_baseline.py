import itertools

import numpy as np

from kwwk import baseline, hmm
from kwwk.hmm import HMMParams, RISKY, SAFE


def small_params(levels=(0.5, 1.0, 3.0)):
    # a two-way chain, so the general recursions are exercised
    return baseline.BaselineParams(
        pi=[0.7, 0.3], A=[[0.9, 0.1], [0.2, 0.8]], rho=3.0, k=[5.0, 2.0],
        mu=0.2, sigma=0.8, levels=np.array(levels),
    )


def brute_force(a, expected, params):
    """Joint probability of every (level, state path), by enumeration."""
    prior = np.exp(baseline.log_level_prior(params.levels, params.mu, params.sigma))
    joint = {}
    for b, c in enumerate(params.levels):
        rho = np.array([c, c * params.rho])
        for path in itertools.product((0, 1), repeat=len(a)):
            p = prior[b] * params.pi[path[0]]
            for t in range(len(a)):
                if t > 0:
                    p *= params.A[path[t - 1], path[t]]
                p *= np.exp(hmm.nb_logpmf(a[t], rho[path[t]] * expected[t], params.k[path[t]]))
            joint[(b, path)] = p
    return joint


def test_grid_is_the_one_the_level_alarm_scans():
    assert len(baseline.LEVELS) == 193
    assert np.isclose(baseline.LEVELS[0], 1 / 16) and np.isclose(baseline.LEVELS[-1], 64)
    assert np.isclose(baseline.LEVELS[96], 2.0)


def test_level_prior_is_a_distribution_centred_on_mu():
    prior = np.exp(baseline.log_level_prior(baseline.LEVELS, 0.3, 0.5))
    assert np.isclose(prior.sum(), 1.0)
    assert np.isclose(np.log(baseline.LEVELS[np.argmax(prior)]), 0.3, atol=0.02)


def test_one_level_at_one_is_the_plain_hmm():
    rng = np.random.default_rng(1)
    expected = rng.uniform(0.5, 8, size=30)
    a = rng.poisson(1.5 * expected).astype(float)
    params = small_params(levels=(1.0,))
    plain = HMMParams(pi=params.pi, A=params.A, rho=[1.0, params.rho], k=params.k)
    assert np.allclose(baseline.filtered_log_odds(a, expected, params),
                       hmm.filtered_log_odds(a, expected, plain))


def test_score_and_likelihood_match_enumeration():
    rng = np.random.default_rng(0)
    params = small_params()
    expected = rng.uniform(0.5, 6, size=7)
    a = rng.poisson(1.5 * expected).astype(float)
    joint = brute_force(a, expected, params)
    assert np.isclose(np.exp(baseline.log_likelihood(a, expected, params)), sum(joint.values()))

    belief = baseline.filtered_posterior(a, expected, params)
    for t in (0, 3, 6):
        prefix = brute_force(a[: t + 1], expected[: t + 1], params)
        risky = sum(p for (_, path), p in prefix.items() if path[-1] == RISKY)
        assert np.isclose(belief[t], risky / sum(prefix.values()))

    post = baseline.baseline_posterior(a, expected, params)
    for b in range(len(params.levels)):
        assert np.isclose(post[b], sum(p for (lv, _), p in joint.items() if lv == b)
                          / sum(joint.values()))


def test_e_step_counts_match_enumeration():
    rng = np.random.default_rng(3)
    params = small_params()
    expected = rng.uniform(0.5, 6, size=6)
    a = rng.poisson(2.0 * expected).astype(float)
    joint = brute_force(a, expected, params)
    total = sum(joint.values())
    log_prior = baseline.log_level_prior(params.levels, params.mu, params.sigma)
    first, xi, w, loglik, _ = baseline._e_step(a, expected, params, log_prior)

    assert np.isclose(np.exp(loglik), total)
    assert np.isclose(first[RISKY], sum(p for (_, path), p in joint.items() if path[0] == RISKY) / total)
    moves = sum(p * sum(path[t] == SAFE and path[t + 1] == RISKY for t in range(len(a) - 1))
                for (_, path), p in joint.items()) / total
    assert np.isclose(xi[SAFE, RISKY], moves)
    assert np.isclose(xi.sum(), len(a) - 1)
    assert np.isclose(w.sum(), 1.0)


def test_a_stable_high_pair_scores_less_than_one_that_rises():
    rng = np.random.default_rng(5)
    params = baseline.default_params(sigma=0.8)
    expected = np.full(60, 10.0)
    high = rng.poisson(3.0 * expected).astype(float)
    rises = np.concatenate([rng.poisson(expected[:30]), rng.poisson(3.0 * expected[30:])]).astype(float)

    always = baseline.filtered_log_odds(high, expected, params)
    change = baseline.filtered_log_odds(rises, expected, params)
    plain = hmm.filtered_log_odds(high, expected, hmm.default_params())

    # the plain model's evidence keeps piling up; here a stable level is capped
    assert plain[-1] > 100
    assert always.max() < 6
    assert abs(always[-1] - always[30]) < 1.5
    assert change[-1] > always.max() + 10
    assert change[:30].max() < 0


def test_score_uses_only_the_past_and_skips_empty_periods():
    rng = np.random.default_rng(7)
    params = baseline.default_params()
    expected = rng.uniform(1, 9, size=40)
    a = rng.poisson(expected).astype(float)
    before = baseline.filtered_log_odds(a, expected, params)

    later = a.copy()
    later[25:] += 50
    assert np.allclose(baseline.filtered_log_odds(later, expected, params)[:25], before[:25])

    # a period with no exposure carries no evidence: with the hazard switched
    # off it leaves the score where it was
    still = baseline.default_params(p_shift=1e-12)
    gap_e, gap_a = np.insert(expected, 10, 0.0), np.insert(a, 10, 0.0)
    with_gap = baseline.filtered_log_odds(gap_a, gap_e, still)
    assert np.all(np.isfinite(with_gap))
    assert np.isclose(with_gap[10], with_gap[9], atol=1e-8)
    assert np.allclose(np.delete(with_gap, 10), baseline.filtered_log_odds(a, expected, still), atol=1e-8)


def simulate(params, n_seq, rng, T=40):
    seqs, levels = [], []
    for _ in range(n_seq):
        expected = rng.uniform(4, 30, size=T)
        c, _, a = baseline.sample(params, expected, rng)
        seqs.append((a, expected))
        levels.append(c)
    return seqs, np.array(levels)


def test_fit_never_lowers_the_objective_and_recovers_parameters():
    rng = np.random.default_rng(11)
    grid = np.exp(np.linspace(np.log(1 / 16), np.log(64), 49))
    truth = baseline.BaselineParams(pi=[0.85, 0.15], A=[[0.97, 0.03], [0.0, 1.0]], rho=3.0,
                                    k=[6.0, 3.0], mu=0.3, sigma=0.6, levels=grid)
    seqs, _ = simulate(truth, 150, rng)
    result = baseline.fit(seqs, baseline.default_params(levels=grid), max_iter=150)

    steps = np.diff(result.log_likelihood)
    assert steps.min() > -1e-6 * abs(result.log_likelihood[-1])
    start = sum(baseline.log_likelihood(a, e, baseline.default_params(levels=grid)) for a, e in seqs)
    end = sum(baseline.log_likelihood(a, e, result.params) for a, e in seqs)
    best = sum(baseline.log_likelihood(a, e, truth) for a, e in seqs)
    assert end > start
    assert end > best - 10          # as good a fit as the parameters that made the data

    p = result.params
    assert abs(p.mu - truth.mu) < 0.2
    assert abs(p.sigma - truth.sigma) < 0.2
    assert abs(np.log(p.rho / truth.rho)) < 0.25
    assert abs(np.log(p.k[SAFE] / truth.k[SAFE])) < 0.4
    assert p.A[RISKY, SAFE] == 0.0   # the one-way chain survives training


def test_baseline_posterior_finds_the_pair_level():
    rng = np.random.default_rng(13)
    params = baseline.default_params(pi_risky=0.0, p_shift=1e-6, sigma=1.0)
    expected = np.full(80, 20.0)
    a = rng.poisson(4.0 * expected).astype(float)
    post = baseline.baseline_posterior(a, expected, params)
    assert abs(np.log(params.levels[np.argmax(post)] / 4.0)) < 0.1
