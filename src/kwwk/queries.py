"""Build openFDA search expressions for drugs and events."""

from __future__ import annotations

DRUG_FIELDS = (
    "patient.drug.medicinalproduct",
    "patient.drug.openfda.generic_name",
    "patient.drug.openfda.brand_name",
    "patient.drug.openfda.substance_name",
)
EVENT_FIELD = "patient.reaction.reactionmeddrapt.exact"
EVENT_FIELD_ANALYZED = "patient.reaction.reactionmeddrapt"
INDICATION_FIELD = "patient.drug.drugindication.exact"


def _quote(term):
    return '"' + term.replace('"', "") + '"'


def drug_clause(terms):
    """Reports that mention any of the given drug names (any role)."""
    parts = [f"{field}:{_quote(t)}" for t in terms for field in DRUG_FIELDS]
    return "(" + " OR ".join(parts) + ")"


def event_clause(preferred_terms, analyzed_terms=()):
    """Reports coded with any of the given MedDRA preferred terms.

    Preferred terms are matched exactly.  ``analyzed_terms`` are matched as
    words on the tokenised field instead, for the rare term that the exact
    field cannot express: FAERS stores "Fournier's gangrene" with a caret in
    place of the apostrophe, which the query syntax reserves.
    """
    parts = [f"{EVENT_FIELD}:{_quote(pt.upper())}" for pt in preferred_terms]
    parts += [f"{EVENT_FIELD_ANALYZED}:{_quote(term)}" for term in analyzed_terms]
    return "(" + " OR ".join(parts) + ")"


def event_clause_for(event):
    """Search clause for one entry of ``events.json``."""
    return event_clause(event["preferred_terms"], event.get("analyzed_terms", ()))


def both_clause(terms, event):
    return drug_clause(terms) + " AND " + event_clause_for(event)


def illness_clause(terms):
    """Reports in which any drug was taken for one of the given indications.

    openFDA lists "Crohn's disease" with a caret for the apostrophe, but only
    accepts the apostrophe in a search.
    """
    return "(" + " OR ".join(
        f"{INDICATION_FIELD}:{_quote(t.replace('^', chr(39)))}" for t in terms) + ")"


def received_between(first, last):
    """Reports received between two days, each written YYYYMMDD."""
    return f"receivedate:[{first} TO {last}]"
