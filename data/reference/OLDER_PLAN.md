# Analysis plan for the unused cases, 2010 to 2019

Written before any report count for these cases was downloaded. The results in
SPEED_PLAN.md and FRESH_PLAN.md were known.

## Why

On the 39 original cases the HMM alarms before BCPNN over 2004 to 2019. The 11
fresh cases could not confirm it, because both methods alarmed on only five.
This plan tests the claim on FDA actions from the same years as the original
cases that no earlier analysis has used.

## Cases

Source: the FDA's yearly lists of Drug Safety Communications from 2010 to
2019, 265 announcements. The FDA has removed them from its site, so they were
read on 2026-12-23 from the copies on archive.org that its page links to.

The rule is the one in FRESH_PLAN.md. The headline must name a drug first
approved in 2004 or later, and the FDA must name a specific adverse event. If
it names two, both are used. Left out are announcements that cover only a
class, remove a warning, name death without a cause, concern dosing or naming
errors, or repeat a pair already used. `older_screening.csv` gives the
decision for every announcement whose headline names such a drug. The others
name an older drug or only a class.

That leaves 25 pairs for 22 drugs (`cases_older.json`). Event terms are in
`events.json`, and events defined earlier keep their terms. The date is that
of the earliest FDA action on the risk that the page names, not counting the
label at approval. No pair or term is added, removed or changed after its
counts are seen.

## Design

The primary test repeats the speed check in SPEED_PLAN.md, with only the cases
changed: the walk-forward replay from 2004-01 to 2019-12, settings learned
each month from earlier data, and each method lined up at 11 false alarms on
the 116 held-out negative controls. The thresholds are therefore already
fixed. The run must first give the published numbers for the original cases.

## What is reported

- **Primary.** HMM (Baum-Welch, level) against BCPNN on the 25 new cases:
  earlier and later alarms where both alarm (sign test).
- **Secondary.** All 25 cases, where never alarming counts as later. PRR and
  GPS. The range from 6 to 23 false alarms. Settings fitted once on the whole
  window. Only the 17 pairs whose drug is in no earlier case. The new and
  original cases together. A 95% interval from resampling drugs.
- **To 2026.** The design of FRESH_PLAN.md, for these cases and for all 36
  that were not among the original 39.

The timing claim is **confirmed** for 2004 to 2019 if the HMM is earlier more
often than later with p below 0.05, **supported but not confirmed** if it is
earlier more often without that, and **not supported** otherwise.

## Known risks

- The window is 2004 to 2019 because these actions fall in it, but I already
  knew that the lead on the original cases is clear there and fades by 2026. A
  good result here says nothing about later years.
- The FDA's lists were public when I chose the original cases, and I did not
  record why these were left out then.
- Eight pairs share a drug with an earlier case, and some pairs share an
  announcement, so they are not independent.
- Some events are close to the illness treated: multiple sclerosis getting
  worse, strokes in patients with atrial fibrillation, new cancers in patients
  with myeloma. Myelodysplastic syndrome is left out of the last one because
  lenalidomide treats it.
- Clobazam's skin reactions share two terms with the DRESS pair in the fresh
  cases.
- Drugs approved in 2017 have few reports by 2019, so several pairs may never
  alarm.

Whatever the outcome, it is reported.
