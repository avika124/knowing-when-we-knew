import numpy as np
import pandas as pd

from kwwk.contingency import adjust_background, cumulative
from kwwk.hmm import expected_count
from kwwk.illness import add_illness_factor, choose_illnesses, illness_factor
from kwwk.queries import illness_clause
from kwwk.replay import sequences, static_scores

COUNTS = ["a", "n_drug", "n_event", "n_total"]


def table(pid="p", periods=8, a=2, n_drug=100, n_event=1002, n_total=100_100):
    return pd.DataFrame({
        "pair_id": pid, "period": [f"{2004 + i // 4}Q{i % 4 + 1}" for i in range(periods)],
        "a": a, "n_drug": n_drug, "n_event": n_event, "n_total": n_total,
    })


def test_illness_choice_keeps_only_characteristic_terms():
    everything = {"PRODUCT USED FOR UNKNOWN INDICATION": 2000, "PAIN": 1000, "HYPERTENSION": 100}
    drug = {"PRODUCT USED FOR UNKNOWN INDICATION": 400, "PAIN": 300, "GLAUCOMA": 200,
            "Glaucoma": 50, "UVEITIS": 10}
    # pain is common everywhere, uveitis is under 2% of the drug's reports,
    # and both spellings of glaucoma are needed for the search
    assert choose_illnesses(drug, 1000, everything, 10_000) == ["GLAUCOMA", "Glaucoma"]


def test_illness_choice_is_capped_at_five():
    drug = {f"ILLNESS {i}": 500 - i for i in range(8)}
    chosen = choose_illnesses(drug, 1000, {"OTHER": 10}, 10_000)
    assert chosen == [f"ILLNESS {i}" for i in range(5)]


def test_factor_recovers_the_illness_rate():
    df = table(periods=40)
    # the event is in 1% of other reports and 3% of same-illness reports
    factor = illness_factor(*(df[c] for c in COUNTS), n_ill=np.full(40, 10_000),
                            n_ill_event=np.full(40, 300))
    assert abs(factor[-1] - 3) < 0.01
    # with almost no same-illness reports it stays near 1
    small = illness_factor(*(df[c] for c in COUNTS), n_ill=np.full(40, 1),
                           n_ill_event=np.zeros(40))
    assert (small > 0.9).all() and (small <= 1).all()


def test_factor_never_looks_ahead():
    df = table(periods=12)
    n_ill, hits = np.full(12, 500), np.full(12, 5)
    later = hits.copy()
    later[6:] = 400
    before = illness_factor(*(df[c] for c in COUNTS), n_ill, hits)
    after = illness_factor(*(df[c] for c in COUNTS), n_ill, later)
    assert np.array_equal(before[:6], after[:6]) and (after[6:] > before[6:]).all()


def test_background_factor_scales_the_expected_count():
    df = table()
    scaled = adjust_background(df.assign(background_factor=3.0))
    old = expected_count(*(df[c] for c in COUNTS))
    new = expected_count(*(scaled[c] for c in COUNTS))
    assert np.allclose(new / old, 3, atol=0.002)
    assert scaled[["a", "n_drug", "n_total"]].equals(df[["a", "n_drug", "n_total"]])
    # the rate cannot pass one
    capped = adjust_background(df.assign(background_factor=1e6))
    assert (capped["n_event"] - capped["a"] <= capped["n_total"] - capped["n_drug"]).all()


def test_every_method_sees_the_new_background():
    df = table()
    scaled = df.assign(background_factor=3.0)
    ratio = static_scores(df)["prr"].to_numpy() / static_scores(scaled)["prr"].to_numpy()
    assert np.allclose(ratio, 3, rtol=0.02)
    assert np.allclose(sequences(scaled)["p"][2] / sequences(df)["p"][2], 3, atol=0.002)
    assert static_scores(scaled)["ic"].iloc[-1] < static_scores(df)["ic"].iloc[-1]


def test_factor_of_one_changes_nothing():
    df = table()
    same = df.assign(background_factor=1.0)
    pd.testing.assert_frame_equal(static_scores(df), static_scores(same), check_dtype=False)
    assert np.array_equal(sequences(df)["p"][2], sequences(same)["p"][2])
    assert cumulative(same)["background_factor"].eq(1).all()


def test_pairs_without_a_group_keep_the_old_background():
    counts = pd.concat([table("p"), table("q")], ignore_index=True)
    illness = table("p")[["pair_id", "period"]].assign(n_ill=1000, n_ill_event=50)
    out = add_illness_factor(counts, illness).set_index("pair_id")["background_factor"]
    assert (out["q"] == 1).all() and (out["p"] > 1).all()


def test_illness_query():
    assert illness_clause(["GLAUCOMA"]) == '(patient.drug.drugindication.exact:"GLAUCOMA")'
    assert "\"CROHN'S DISEASE\"" in illness_clause(["CROHN^S DISEASE"])
