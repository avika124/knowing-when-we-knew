import numpy as np

from kwwk.speed import (
    bootstrap_net_earlier, compare_leads, first_alarms, target_for, threshold_allowing,
    threshold_table,
)


def test_thresholds_follow_the_tuning_rule():
    peaks = [np.arange(10.0), np.arange(20.0)]
    table = threshold_table(peaks, targets=[0.1, 0.5])
    # one of ten controls may alarm, so the threshold sits just above the second highest
    assert table.shape == (2, 2)
    assert 8 < table[0, 0] < 8.001 and 17 < table[0, 1] < 17.001
    assert (table[1] < table[0]).all()


def test_first_alarm_uses_the_threshold_of_each_period():
    scores = np.array([[1.0, 5.0, 5.0], [0.0, 0.0, 0.0]])
    thresholds = np.array([[2.0, 6.0, 4.0], [1.0, 9.0, 9.0]])
    assert first_alarms(scores, thresholds).tolist() == [[2, -1], [0, -1]]


def test_target_for_takes_the_largest_target_within_the_limit():
    alarmed = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 0], [1, 1, 1]], dtype=bool)
    assert target_for(alarmed, 1) == 2
    assert target_for(alarmed, 3) == 3
    assert target_for(alarmed, 1, weights=[2, 1, 0]) == 0
    assert target_for(alarmed[3:], 1) == -1


def test_compare_leads_counts_missing_alarms_as_later():
    nan = np.nan
    out = compare_leads([5, 3, 2, nan, 1, nan], [1, 3, 4, 2, nan, nan])
    assert (out["both_alarm"], out["earlier"], out["tied"], out["later"]) == (3, 1, 1, 1)
    assert (out["all_earlier"], out["all_later"]) == (2, 2)


def test_a_method_that_only_alarms_more_has_no_lead_once_lined_up():
    # one score read at two different thresholds: the looser reading looks faster
    rng = np.random.default_rng(0)
    scores = np.maximum.accumulate(rng.normal(size=(60, 40)).cumsum(axis=1), axis=1)
    controls, cases = scores[:40], scores[40:] + 3
    tau = np.linspace(20, 0, 81)[:, None] * np.ones(40)
    hits, leads = first_alarms(controls, tau), first_alarms(cases, tau).astype(float)
    leads = np.where(leads < 0, np.nan, 40 - leads)
    strict, loose = target_for(hits >= 0, 4), target_for(hits >= 0, 16)
    assert compare_leads(leads[loose], leads[strict])["earlier"] > 0
    row = target_for(hits >= 0, 8)
    same = compare_leads(leads[row], leads[row])
    assert same["earlier"] == same["later"] == 0
    drugs = [f"d{i}" for i in range(40)]
    assert bootstrap_net_earlier((hits >= 0, leads), (hits >= 0, leads), drugs,
                                 [f"c{i}" for i in range(20)], 0.2, n_boot=50) == (0.0, 0.0)


def test_threshold_allowing_counts_controls():
    peaks = np.array([5.0, 1.0, 4.0, 3.0, 2.0])
    for allowed in range(5):
        assert (peaks >= threshold_allowing(peaks, allowed)).sum() == allowed
