"""Tests for the walk-forward replay."""

import numpy as np
import pandas as pd

from kwwk import prospective
from kwwk.contingency import quarter_range
from kwwk.experiment import run_analysis, time_alarms

FIRST, LAST = "2004Q1", "2007Q4"
CASE = {"pair_id": "case0", "drug": "casedrug", "event": "e", "action_date": "2007-06-30"}


def small_history(seed=0):
    """Twelve control pairs and one case whose rate triples half way through."""
    rng = np.random.default_rng(seed)
    quarters = quarter_range(FIRST, LAST)
    frames = []
    for i in range(12):
        rate = 3.0 if i >= 8 else 1.0             # the last four are positives
        frames.append(pd.DataFrame({
            "pair_id": f"p{i}", "drug": f"d{i}", "event": "e", "group": "omop",
            "label": int(i >= 8), "split": "tune" if i % 2 else "test", "period": quarters,
            "a": rng.poisson(20 * rate, len(quarters)), "n_drug": 1000,
            "n_event": 2000, "n_total": 100_000,
        }))
    lift = np.where(np.arange(len(quarters)) >= 8, 3.0, 1.0)
    frames.append(pd.DataFrame({
        "pair_id": "case0", "drug": "casedrug", "event": "e", "group": "case", "label": 1,
        "split": "eval", "period": quarters, "a": rng.poisson(20 * lift),
        "n_drug": 1000, "n_event": 2000, "n_total": 100_000,
    }))
    return pd.concat(frames, ignore_index=True)


def test_tuning_pool_grows_with_exposure_and_skips_case_drugs():
    history = small_history()
    history.loc[history["pair_id"] == "p1", "n_drug"] = 10       # 10 reports a quarter
    early = prospective.tuning_pool(history, "2004Q4", {"d3"}, min_drug_reports=100)
    late = prospective.tuning_pool(history, "2006Q4", {"d3"}, min_drug_reports=100)
    assert "p1" not in early[0] and "p1" in late[0]              # 40 reports, then 120
    assert "p3" not in early[0] + late[0]                        # its drug is a case drug
    assert set(early[0] + early[1]) <= {f"p{i}" for i in range(1, 12, 2)}   # tuning half only


def test_walk_forward_never_uses_later_data():
    history = small_history()
    scored = ["case0", "p0", "p2"]
    alarms, settings = prospective.walk_forward(history, [CASE], FIRST, LAST, scored, burn_in=4)
    assert alarms["period"].min() == "2005Q1"                    # nothing in the burn-in
    assert (settings["learned_up_to"] < settings["period"]).all()

    changed = history.copy()
    later = changed["period"] > "2006Q2"
    changed.loc[later, "a"] = changed.loc[later, "a"] * 4 + 7
    again, again_settings = prospective.walk_forward(changed, [CASE], FIRST, LAST, scored,
                                                     burn_in=4)
    keep = alarms["period"] <= "2006Q2"
    pd.testing.assert_frame_equal(alarms[keep].reset_index(drop=True),
                                  again[again["period"] <= "2006Q2"].reset_index(drop=True))
    same = settings["period"] <= "2006Q3"                        # learned up to 2006Q2
    pd.testing.assert_frame_equal(settings[same], again_settings[same])


def test_fixed_settings_match_the_main_replay():
    history = small_history()
    analysis = run_analysis(history, [dict(CASE)], FIRST, LAST, hold_out_case_drugs=True)
    expected = time_alarms(analysis)
    expected = expected[expected["operating_point"] == "matched"].set_index("method")

    fixed = prospective.fixed_settings(history, [CASE], FIRST, LAST, ["case0"], burn_in=0)
    table = prospective.case_alarms(fixed, [CASE]).set_index("method")
    assert expected["alarm_period"].notna().any()                # the comparison is not empty
    for method in expected.index:
        ours, theirs = table.loc[method, "alarm_period"], expected.loc[method, "alarm_period"]
        assert (pd.isna(ours) and pd.isna(theirs)) or ours == theirs
        assert table.loc[method, "standing_at_action"] == expected.loc[method, "standing_at_action"]


def test_case_alarms_and_false_alarm_share():
    alarms = pd.DataFrame({
        "pair_id": ["case0"] * 3 + ["n1"] * 3 + ["n2"] * 3,
        "period": ["2007Q1", "2007Q2", "2007Q3"] * 3, "method": "M",
        "alarm": [True, False, True, False, False, False, False, True, False],
    })
    # 2007Q2 is complete on 1 July, so it is the last period known before a mid-August action
    row = prospective.case_alarms(alarms, [dict(CASE, action_date="2007-08-15")]).iloc[0]
    assert row["alarm_period"] == "2007Q1" and row["before_action"]
    assert not row["standing_at_action"]         # the rule was no longer met in 2007Q2
    # for a June action only 2007Q1 is known, and the rule was met then
    assert prospective.case_alarms(alarms, [CASE]).iloc[0]["standing_at_action"]
    assert prospective.ever_alarmed(alarms, ["n1", "n2"])["M"] == 0.5
