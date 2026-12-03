"""Tests for the decision analysis, the simulator and the bootstrap interval."""

import numpy as np
import pandas as pd

from kwwk import decision, hmm, simulate
from kwwk.contingency import quarter_range
from kwwk.evaluate import cluster_interval
from kwwk.experiment import select_pairs, split_ids


# ---------------------------------------------------------------- decision

def test_belief_transition_matrix_is_stochastic():
    p, M = decision.belief_transitions(hmm.default_params(), expected=10.0, grid=201)
    assert np.allclose(M.sum(axis=1), 1.0, atol=1e-8)
    assert (M >= 0).all()
    # once risky is certain it stays certain (absorbing state)
    assert np.isclose(M[-1, -1], 1.0)


def test_value_function_never_exceeds_the_cost_of_stopping():
    p, M = decision.belief_transitions(hmm.default_params(), expected=10.0, grid=201)
    value, threshold = decision.solve(p, M, cost_false_alarm=8.0)
    assert np.all(value <= 8.0 * (1 - p) + 1e-9)
    assert np.isclose(value[-1], 0.0)          # certain risk: alarm at once, no cost
    assert 0 < threshold < 1
    # the policy is a threshold: wait below it, alarm above it
    stop = 8.0 * (1 - p)
    assert np.all(value[p >= threshold] >= stop[p >= threshold] - 1e-9)
    assert np.all(value[p < threshold] < stop[p < threshold])


def test_costlier_false_alarms_demand_more_certainty():
    params = hmm.default_params()
    thresholds = [decision.optimal_threshold(params, 10.0, c, grid=201) for c in (1, 4, 16, 64)]
    assert all(a < b for a, b in zip(thresholds, thresholds[1:]))
    assert decision.optimal_threshold(params, 10.0, 1e-6, grid=201) < 0.02   # nearly free to alarm


def test_implied_cost_ratio_inverts_the_optimal_threshold():
    params = hmm.default_params()
    ratio = decision.implied_cost_ratio(params, 10.0, threshold=0.5, grid=201)
    assert decision.optimal_threshold(params, 10.0, ratio * 1.05, grid=201) >= 0.5
    assert decision.optimal_threshold(params, 10.0, ratio * 0.95, grid=201) < 0.5


# --------------------------------------------------------------- simulation

def real_like_counts(n_pairs=6, T=28):
    quarters = quarter_range("2004Q1", "2010Q4")[:T]
    frames = []
    for i in range(n_pairs):
        frames.append(pd.DataFrame({
            "pair_id": f"p{i}", "drug": f"d{i}", "event": "e", "group": "omop", "label": 0,
            "split": "tune" if i % 2 else "test", "period": quarters,
            "a": 5, "n_drug": 1000 + 100 * i, "n_event": 2000, "n_total": 100_000,
        }))
    return pd.concat(frames, ignore_index=True)


def test_simulated_pairs_keep_real_volumes_and_respect_the_onset():
    profiles = simulate.exposure_profiles(real_like_counts())
    rng = np.random.default_rng(0)
    counts, truth = simulate.simulate(profiles, 200, rng, effect=5.0, onset=14, label=1)
    assert (counts["a"] <= counts["n_drug"]).all() and (counts["a"] >= 0).all()
    assert counts.groupby("pair_id").size().eq(28).all()
    assert (truth["onset"] == 14).all() and (truth["baseline"] == 1.0).all()

    wide = counts.pivot(index="pair_id", columns="period", values="a").to_numpy()
    before, after = wide[:, :14].mean(), wide[:, 14:].mean()
    assert 4.0 < after / before < 6.0          # the rate was multiplied by 5


def test_null_pairs_have_no_onset_and_confounding_spreads_the_baseline():
    profiles = simulate.exposure_profiles(real_like_counts())
    rng = np.random.default_rng(1)
    _, truth = simulate.simulate(profiles, 300, rng, baseline_sd=0.5)
    assert (truth["onset"] == -1).all()
    assert 0.4 < np.log(truth["baseline"]).std() < 0.6


def test_detection_delay_outcomes():
    delay, premature, missed = simulate.detection_delay(
        alarm_index=[12, 5, -1, 10], onset=[10, 10, 10, 10], horizon=28)
    assert delay[0] == 2 and delay[3] == 0
    assert premature.tolist() == [False, True, False, False] and np.isnan(delay[1])
    assert missed.tolist() == [False, False, True, False] and delay[2] == 18


# ------------------------------------------------------- bootstrap, selection

def test_cluster_interval_brackets_the_rate_and_is_reproducible():
    rng = np.random.default_rng(0)
    alarmed = rng.random(120) < 0.3
    clusters = np.repeat(np.arange(40), 3)
    low, high = cluster_interval(alarmed, clusters)
    assert low < alarmed.mean() < high
    assert (low, high) == cluster_interval(alarmed, clusters)
    # perfectly correlated pairs within a drug make the interval wider
    grouped = np.repeat(rng.random(40) < 0.3, 3)
    wide = cluster_interval(grouped, clusters)
    independent = cluster_interval(grouped, np.arange(120))
    assert wide[1] - wide[0] > independent[1] - independent[0]


def test_select_pairs_keeps_cases_and_drops_thin_controls():
    counts = real_like_counts()
    counts.loc[counts["pair_id"] == "p0", "n_drug"] = 1          # 28 reports in total
    counts.loc[counts["pair_id"] == "p1", ["group", "n_drug"]] = ["case", 1]
    kept, dropped = select_pairs(counts, "2004Q1", "2010Q4", min_drug_reports=100)
    assert dropped == 1
    assert "p0" not in set(kept["pair_id"]) and "p1" in set(kept["pair_id"])
    ids = split_ids(kept)
    assert set(ids) == {"tune_neg", "tune_pos", "test_neg", "test_pos"}
    assert not set(ids["tune_neg"]) & set(ids["test_neg"])


# ------------------------------------------------- CUSUM, periods, injection

def test_cusum_resets_at_zero_and_rises_under_a_shift():
    from kwwk.cusum import cusum_statistic
    expected = np.full(12, 10.0)
    quiet = cusum_statistic(np.full(12, 9.0), expected)
    assert np.all(quiet == 0.0)                      # evidence against never accumulates
    counts = np.r_[np.full(6, 9.0), np.full(6, 30.0)]
    path = cusum_statistic(counts, expected)
    assert np.all(path[:6] == 0.0) and np.all(np.diff(path[5:]) > 0)
    # a long quiet history does not delay the reaction, unlike a cumulative score
    long_history = cusum_statistic(np.r_[np.full(60, 9.0), np.full(6, 30.0)], np.full(66, 10.0))
    assert np.allclose(long_history[-6:], path[-6:])


def test_cusum_ignores_periods_without_exposure():
    from kwwk.cusum import cusum_statistic
    path = cusum_statistic([30, 0, 0, 30], [10.0, 0.0, 0.0, 10.0])
    assert path[1] == path[0] and path[2] == path[0] and path[3] > path[2]


def test_monthly_and_quarterly_period_labels():
    from kwwk.contingency import period_end, period_of, period_range, to_periods
    assert period_of("20070521", "Q") == "2007Q2" and period_of("20070521", "M") == "2007-05"
    months = period_range("2006-11", "2007-02", "M")
    assert months == ["2006-11", "2006-12", "2007-01", "2007-02"]
    assert months == sorted(months)                  # string order is time order
    assert str(period_end("2007-02").date()) == "2007-02-28"
    assert str(period_end("2007Q2").date()) == "2007-06-30"
    daily = {"20061130": 1, "20061201": 2, "20070131": 4, "20070301": 99}
    assert to_periods(daily, months, "M") == [1, 2, 4, 0]


def test_injection_leaves_the_past_untouched_and_keeps_margins_consistent():
    base = real_like_counts(n_pairs=4)
    rng = np.random.default_rng(0)
    injected, truth = simulate.inject(base, rng, effect=6.0, onset=(10, 10), replicates=3)
    assert len(truth) == 12 and (truth["onset"] == 10).all()
    periods = sorted(base["period"].unique())
    for new_id, row in truth.iterrows():
        before = base[base["pair_id"] == row["source"]].set_index("period")
        after = injected[injected["pair_id"] == new_id].set_index("period")
        early = periods[:10]
        assert after.loc[early, "a"].equals(before.loc[early, "a"])
        extra = after["a"] - before["a"]
        assert (extra >= 0).all() and extra.loc[periods[10:]].sum() > 0
        for column in ("n_drug", "n_event", "n_total"):      # added to every margin
            assert (after[column] - before[column]).equals(extra)


def test_post_2004_cases_do_not_disturb_the_primary_split():
    from kwwk.experiment import cases_for
    from kwwk.reference import load_pairs
    primary, everything = cases_for(("core", "stretch")), cases_for()
    assert len(primary) == 7 and len(everything) == 40
    assert len({c["pair_id"] for c in everything}) == 40     # one drug may have several events
    assert all(c["evidence"] in ("reports", "trial") for c in everything)
    # sitagliptin is a post-2004 case and also an OMOP control drug: its control
    # pairs keep their original split, and the extended analysis holds them out itself
    splits = {p.split for p in load_pairs() if p.drug == "sitagliptin" and p.group == "omop"}
    assert splits == {"tune"}


def test_select_pairs_can_limit_the_cases():
    counts = real_like_counts()
    counts.loc[counts["pair_id"].isin(["p0", "p1"]), "group"] = "case"
    kept, _ = select_pairs(counts, "2004Q1", "2010Q4", 100, case_ids=["p1"])
    assert "p1" in set(kept["pair_id"]) and "p0" not in set(kept["pair_id"])


def test_exact_tests_and_cluster_bootstrap():
    from kwwk.stats import cluster_bootstrap_mean, fisher_two_sided, mcnemar_exact, sign_test
    assert mcnemar_exact(0, 0) == 1.0
    assert np.isclose(mcnemar_exact(5, 0), 2 * 0.5 ** 5)
    assert mcnemar_exact(3, 3) == 1.0
    assert np.isclose(sign_test([1, 2, 3, -1, 0, np.nan]), mcnemar_exact(3, 1))
    assert fisher_two_sided(9, 10, 1, 10) < 0.01 < fisher_two_sided(5, 10, 4, 10)
    values = np.r_[np.ones(30), np.zeros(30)]
    point, low, high = cluster_bootstrap_mean(values, np.arange(60))
    assert point == 0.5 and low < 0.5 < high
    # three perfectly correlated items per cluster widen the interval
    wide = cluster_bootstrap_mean(np.repeat(values, 3), np.repeat(np.arange(60), 3))
    narrow = cluster_bootstrap_mean(np.repeat(values, 3), np.arange(180))
    assert wide[2] - wide[1] > narrow[2] - narrow[1]


def test_swapping_the_split_exchanges_the_halves():
    counts = real_like_counts(n_pairs=6)
    normal, swapped = split_ids(counts), split_ids(counts, swap=True)
    assert set(normal["tune_neg"]) == set(swapped["test_neg"])
    assert set(normal["test_neg"]) == set(swapped["tune_neg"])
