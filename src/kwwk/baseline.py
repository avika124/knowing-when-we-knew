"""Hidden Markov model in which every pair has its own baseline reporting rate.

The main model assumes that a safe pair reports at the background rate, so a
pair that is stably high for an innocent reason looks risky, and the level
alarm corrects for that afterwards.  Here the correction is part of the model.

    c                      the pair's constant baseline, on a grid of levels
    log c                  normal(mu, sigma) across pairs, cut to the grid
    a_t | safe, c          NegBin(mean = c * E_t,        shape = k_safe)
    a_t | risky, c         NegBin(mean = c * rho * E_t,  shape = k_risky)

The chain is the main model's: safe to risky, one way.  For a fixed level the
model is an ordinary two-state HMM, so the forward recursion runs once per
level and the baseline is summed out with its prior.  The score is the
filtered log-odds that the pair is risky, using reports up to that period.

A pair that is high from its first report can be a high baseline or a pair
that started out risky.  Only the prior over baselines separates the two, so
the evidence from a stable level is bounded, while a change keeps adding up.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from .hmm import RISKY, SAFE, logsumexp, nb_logpmf

# the grid of baseline multipliers that hmm.detection_level scans
LEVELS = np.exp(np.linspace(np.log(1 / 16), np.log(64), 193))


@dataclass
class BaselineParams:
    pi: np.ndarray        # initial state distribution, shape (2,)
    A: np.ndarray         # transition matrix, shape (2, 2)
    rho: float            # risky reporting relative to the pair's own baseline
    k: np.ndarray         # negative-binomial shape per state, shape (2,)
    mu: float             # mean of log baseline across pairs
    sigma: float          # standard deviation of log baseline across pairs
    levels: np.ndarray = field(default_factory=lambda: LEVELS.copy())

    def __post_init__(self):
        self.pi = np.asarray(self.pi, dtype=float)
        self.A = np.asarray(self.A, dtype=float)
        self.k = np.asarray(self.k, dtype=float)
        self.levels = np.asarray(self.levels, dtype=float)
        self.rho, self.mu, self.sigma = float(self.rho), float(self.mu), float(self.sigma)

    def copy(self):
        return BaselineParams(self.pi.copy(), self.A.copy(), self.rho, self.k.copy(),
                              self.mu, self.sigma, self.levels.copy())

    def as_dict(self):
        return {
            "pi_risky": float(self.pi[RISKY]),
            "p_safe_to_risky": float(self.A[SAFE, RISKY]),
            "p_risky_to_safe": float(self.A[RISKY, SAFE]),
            "rho_risky": self.rho,
            "k_safe": float(self.k[SAFE]),
            "k_risky": float(self.k[RISKY]),
            "baseline_median": float(np.exp(self.mu)),
            "baseline_log_sd": self.sigma,
        }


def default_params(pi_risky=0.05, p_shift=0.02, rho=2.0, k=4.0, mu=0.0, sigma=1.0,
                   levels=None):
    """Starting values: the main model's priors and a wide prior over baselines."""
    return BaselineParams(
        pi=[1 - pi_risky, pi_risky],
        A=[[1 - p_shift, p_shift], [0.0, 1.0]],
        rho=rho, k=[k, k], mu=mu, sigma=sigma,
        levels=LEVELS.copy() if levels is None else levels,
    )


def _log(x):
    with np.errstate(divide="ignore"):
        return np.log(x)


def log_level_prior(levels, mu, sigma):
    """log P(c = level) for a normal on log c, renormalised on the grid."""
    z = (np.log(levels) - mu) / sigma
    weight = -0.5 * z * z
    return weight - logsumexp(weight)


def _loglik(a, expected, params):
    """loglik[t, b, j]: period t, baseline level b, state j."""
    a = np.asarray(a, dtype=float)
    expected = np.asarray(expected, dtype=float)
    base = params.levels[None, :] * expected[:, None]
    out = np.empty((len(a), len(params.levels), 2))
    out[:, :, SAFE] = nb_logpmf(a[:, None], base, params.k[SAFE])
    out[:, :, RISKY] = nb_logpmf(a[:, None], params.rho * base, params.k[RISKY])
    out[expected <= 0] = 0.0   # a period without exposure carries no information
    return out


def _forward(loglik, params):
    """Forward recursion for every level at once: log_alpha[t, b, j]."""
    log_A = _log(params.A)
    log_alpha = np.empty_like(loglik)
    log_alpha[0] = _log(params.pi)[None, :] + loglik[0]
    for t in range(1, loglik.shape[0]):
        log_alpha[t] = logsumexp(log_alpha[t - 1][:, :, None] + log_A[None, :, :], axis=1) + loglik[t]
    return log_alpha


def _backward(loglik, params):
    log_A = _log(params.A)
    log_beta = np.zeros_like(loglik)
    for t in range(loglik.shape[0] - 2, -1, -1):
        log_beta[t] = logsumexp(log_A[None, :, :] + (loglik[t + 1] + log_beta[t + 1])[:, None, :], axis=2)
    return log_beta


def filtered_log_odds(a, expected, params):
    """log [ P(risky | o_1..t) / P(safe | o_1..t) ] with the baseline summed out."""
    log_alpha = _forward(_loglik(a, expected, params), params)
    joint = log_alpha + log_level_prior(params.levels, params.mu, params.sigma)[None, :, None]
    return logsumexp(joint[:, :, RISKY], axis=1) - logsumexp(joint[:, :, SAFE], axis=1)


def filtered_posterior(a, expected, params):
    """P(risky | o_1..t) with the baseline summed out."""
    return 1.0 / (1.0 + np.exp(-filtered_log_odds(a, expected, params)))


def baseline_posterior(a, expected, params):
    """Posterior over the baseline level given the whole sequence."""
    log_alpha = _forward(_loglik(a, expected, params), params)
    weight = logsumexp(log_alpha[-1], axis=1) + log_level_prior(params.levels, params.mu, params.sigma)
    return np.exp(weight - logsumexp(weight))


def log_likelihood(a, expected, params):
    log_alpha = _forward(_loglik(a, expected, params), params)
    weight = logsumexp(log_alpha[-1], axis=1) + log_level_prior(params.levels, params.mu, params.sigma)
    return float(logsumexp(weight))


# --------------------------------------------------------------------------- #
# Learning (generalised EM)
# --------------------------------------------------------------------------- #

@dataclass
class FitResult:
    params: BaselineParams
    log_likelihood: list = field(default_factory=list)
    converged: bool = False


KEEP = 1e-9   # baseline levels with less posterior weight are left out of the emission step


def _e_step(a, expected, params, log_prior):
    """Expected counts for one sequence, with the baseline as a hidden variable too."""
    loglik = _loglik(a, expected, params)
    log_alpha = _forward(loglik, params)
    log_beta = _backward(loglik, params)
    per_level = logsumexp(log_alpha[-1], axis=1)          # log P(o | level b)
    weight = per_level + log_prior
    total = logsumexp(weight)
    w = np.exp(weight - total)                            # P(level b | o)

    gamma = np.exp(log_alpha + log_beta - per_level[None, :, None]) * w[None, :, None]
    log_A = _log(params.A)
    log_xi = (
        log_alpha[:-1, :, :, None] + log_A[None, None, :, :]
        + (loglik[1:] + log_beta[1:])[:, :, None, :] - per_level[None, :, None, None]
    )
    xi = (np.exp(log_xi) * w[None, :, None, None]).sum(axis=(0, 1))

    live = np.nonzero(w > KEEP)[0]
    exposed = expected > 0
    stats = (
        np.repeat(a[exposed], len(live)),
        (params.levels[live][None, :] * expected[exposed][:, None]).ravel(),
        gamma[exposed][:, live, :].reshape(-1, 2),
    )
    return gamma[0].sum(axis=0), xi, w, float(total), stats


def _fit_prior(levels, weights, mu0, sigma0, sigma_bounds=(0.05, 3.0)):
    """Maximise the expected log prior over (mu, sigma) on the grid."""
    log_c = np.log(levels)

    def objective(theta):
        return -np.sum(weights * log_level_prior(levels, theta[0], np.exp(theta[1])))

    start = np.array([mu0, np.log(sigma0)])
    bounds = [(log_c[0], log_c[-1]), tuple(np.log(sigma_bounds))]
    best = minimize(objective, start, method="L-BFGS-B", bounds=bounds)
    if not np.isfinite(best.fun) or best.fun > objective(start):
        return mu0, sigma0
    return float(best.x[0]), float(np.exp(best.x[1]))


def _fit_state(a, base, weights, start, bounds, with_rho):
    """Weighted maximum likelihood for one state's shape, and rho for the risky state."""
    keep = weights > 1e-12
    a, base, weights = a[keep], base[keep], weights[keep]
    if weights.sum() < 1e-8:
        return start

    def objective(theta):
        value = np.exp(theta)
        rho, k = (value[0], value[1]) if with_rho else (1.0, value[0])
        return -np.sum(weights * nb_logpmf(a, rho * base, k))

    x0 = np.log(start)
    best = minimize(objective, x0, method="L-BFGS-B", bounds=[tuple(np.log(b)) for b in bounds])
    if not np.isfinite(best.fun) or best.fun > objective(x0):
        return start
    return tuple(float(v) for v in np.exp(best.x))


def fit(sequences, init, max_iter=200, tol=1e-7, pseudo_count=1.0,
        rho_bounds=(1.0, 50.0), k_bounds=(0.05, 500.0)):
    """Learn every parameter from unlabelled sequences by generalised EM.

    The hidden variables of a sequence are its baseline level and its state
    path.  The E-step runs forward-backward once per level and weights each
    level by its posterior.  The M-step updates the chain in closed form and
    the prior over baselines and the emission parameters numerically; each
    numeric step is kept only if it improves its part of the objective.
    """
    params = init.copy()
    sequences = [(np.asarray(a, dtype=float), np.asarray(e, dtype=float)) for a, e in sequences]
    allowed, pi_allowed = init.A > 0, init.pi > 0
    history, converged = [], False

    for _ in range(max_iter):
        log_prior = log_level_prior(params.levels, params.mu, params.sigma)
        pi_counts, trans_counts = np.zeros(2), np.zeros((2, 2))
        level_weight = np.zeros(len(params.levels))
        total, parts = 0.0, []
        for a, expected in sequences:
            first, xi, w, loglik, stats = _e_step(a, expected, params, log_prior)
            pi_counts += first
            trans_counts += xi
            level_weight += w
            total += loglik
            parts.append(stats)

        penalty = pseudo_count * (
            np.sum(np.log(params.pi[pi_allowed])) + np.sum(np.log(params.A[allowed]))
        )
        history.append(total + penalty)
        if len(history) > 1 and abs(history[-1] - history[-2]) < tol * abs(history[-2]):
            converged = True
            break

        new = params.copy()
        pi_post = np.where(pi_allowed, pi_counts + pseudo_count, 0.0)
        new.pi = pi_post / pi_post.sum()
        A_post = np.where(allowed, trans_counts + pseudo_count, 0.0)
        new.A = A_post / A_post.sum(axis=1, keepdims=True)
        new.mu, new.sigma = _fit_prior(params.levels, level_weight, params.mu, params.sigma)

        all_a = np.concatenate([p[0] for p in parts])
        all_base = np.concatenate([p[1] for p in parts])
        all_g = np.concatenate([p[2] for p in parts])
        (new.k[SAFE],) = _fit_state(all_a, all_base, all_g[:, SAFE], (params.k[SAFE],),
                                    [k_bounds], with_rho=False)
        new.rho, new.k[RISKY] = _fit_state(all_a, all_base, all_g[:, RISKY],
                                           (params.rho, params.k[RISKY]),
                                           [rho_bounds, k_bounds], with_rho=True)
        params = new

    return FitResult(params=params, log_likelihood=history, converged=converged)


def sample(params, expected, rng):
    """Draw a baseline, a hidden path and counts for one expected-count series."""
    expected = np.asarray(expected, dtype=float)
    prior = np.exp(log_level_prior(params.levels, params.mu, params.sigma))
    c = float(rng.choice(params.levels, p=prior))
    z = np.empty(len(expected), dtype=int)
    z[0] = rng.choice(2, p=params.pi)
    for t in range(1, len(expected)):
        z[t] = rng.choice(2, p=params.A[z[t - 1]])
    mean = c * np.where(z == RISKY, params.rho, 1.0)
    rate = rng.gamma(shape=params.k[z], scale=mean / params.k[z])
    return c, z, rng.poisson(rate * expected)
