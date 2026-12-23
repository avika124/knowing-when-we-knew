"""Compare a drug with other drugs used for the same illness.

The usual background is every report that does not mention the drug.  Patients
with one illness may report an event more often whatever they take, so a
harmless drug for that illness looks risky.  Here the background event rate is
multiplied by an illness factor: how much more often the event is reported by
patients with the drug's illnesses who take other drugs.

The rules are fixed in data/reference/ILLNESS_PLAN.md.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

MIN_SHARE = 0.02    # share of the drug's reports that carry the term
MIN_LIFT = 10.0     # how much more common the term is than in all reports
MAX_TERMS = 5
SHRINK = 5.0        # reports added to both sides of the illness factor

NOT_AN_ILLNESS = {
    "PROPHYLAXIS", "PREMEDICATION", "OFF LABEL USE", "OVERDOSE", "SUICIDE ATTEMPT",
    "DRUG ABUSE", "ILL-DEFINED DISORDER",
}


def names_an_illness(term):
    term = term.upper()
    return not (term in NOT_AN_ILLNESS or "UNKNOWN INDICATION" in term or "EXPOSURE" in term)


def _merge_case(counts):
    merged = defaultdict(int)
    for term, n in counts.items():
        merged[term.upper()] += n
    return dict(merged)


def choose_illnesses(drug_terms, n_drug, all_terms, n_all):
    """Indication terms that characterise a drug, the most common first.

    ``drug_terms`` and ``all_terms`` map a term to its number of reports, among
    the drug's reports and among all reports.  Returns the terms as they are
    spelled in ``drug_terms``, because the search field is case sensitive.
    """
    merged, overall = _merge_case(drug_terms), _merge_case(all_terms)
    floor = min(all_terms.values())
    kept = []
    for term, n in sorted(merged.items(), key=lambda item: (-item[1], item[0])):
        lift = (n / n_drug) / (overall.get(term, floor) / n_all)
        if names_an_illness(term) and n / n_drug >= MIN_SHARE and lift >= MIN_LIFT:
            kept.append(term)
    kept = set(kept[:MAX_TERMS])
    return sorted(t for t in drug_terms if t.upper() in kept)


def illness_factor(a, n_drug, n_event, n_total, n_ill, n_ill_event, shrink=SHRINK):
    """Illness factor per period, from reports up to that period only.

    The first four arguments are a pair's counts per period.  ``n_ill`` and
    ``n_ill_event`` count the reports in the same-illness group, and those
    among them that name the event.
    """
    a, n_drug, n_event, n_total, n_ill, n_ill_event = (
        np.asarray(x, dtype=float) for x in (a, n_drug, n_event, n_total, n_ill, n_ill_event)
    )
    rate = (n_event - a) / np.maximum(n_total - n_drug, 1.0)
    observed, expected = np.cumsum(n_ill_event), np.cumsum(n_ill * rate)
    return (observed + shrink) / (expected + shrink)


def add_illness_factor(counts, illness):
    """Attach ``background_factor`` to a table of counts per pair and period.

    ``illness`` holds pair_id, period, n_ill and n_ill_event.  A pair without a
    same-illness group gets a factor of 1.  The factor accumulates from the
    first period in ``counts``, so cut the table to its window first.
    """
    out = counts.merge(illness[["pair_id", "period", "n_ill", "n_ill_event"]],
                       on=["pair_id", "period"], how="left", validate="one_to_one")
    out[["n_ill", "n_ill_event"]] = out[["n_ill", "n_ill_event"]].fillna(0)
    out = out.sort_values(["pair_id", "period"]).reset_index(drop=True)
    out["background_factor"] = 1.0
    columns = ["a", "n_drug", "n_event", "n_total", "n_ill", "n_ill_event"]
    for _, rows in out.groupby("pair_id", sort=False).groups.items():
        out.loc[rows, "background_factor"] = illness_factor(
            *(out.loc[rows, c].to_numpy() for c in columns))
    return out.drop(columns=["n_ill", "n_ill_event"])
