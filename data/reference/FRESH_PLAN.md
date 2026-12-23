# Analysis plan for the fresh cases, 2020 to 2026

Written before any report count for these cases was downloaded.

## Why

The HMM alarms before BCPNN on the 39 cases, also at equal false alarms. Those
cases suggested the result, so they cannot also be the test of it. This plan
tests it on FDA actions that no earlier analysis has touched.

## Cases

Source: every announcement on the FDA's Drug Safety Communications page, 44
from 2020-01-14 to 2026-11-09, read on 2026-12-23. The rule is the one used
for batch 2: the FDA names a specific adverse event for a drug first approved
in 2004 or later. Announcements are left out if they cover only a class,
remove a warning, name death without a cause, come after the data ends in
2026-09, or repeat a pair already used. `fresh_screening.csv` gives the
decision for all 44.

That leaves 11 pairs for 10 drugs (`cases_fresh.json`). The date is that of
the earliest FDA action on the risk that the page names. If it gives only a
month, the first day is used. Event terms are in `events.json`. No pair or
term is added, removed or changed after its counts are seen.

## Design

- The model is frozen. The HMM keeps the parameters published for the 2004 to
  2019 replay. Nothing is learned from 2020 or later.
- The replay runs in months from 2004-01 to 2026-09. No method can alarm in the
  first 12 months, as in the speed check.
- Each method has one threshold. As in SPEED_PLAN.md, it is the loosest at
  which at most 11 of the 116 held-out negative controls ever alarm, now over
  the longer window. New cases play no part in setting it.
- Every rule that was fixed before stays: the three-report minimum, the scores
  and the methods.

## What is reported

- **Primary.** HMM (Baum-Welch, level) against BCPNN on the new cases: earlier
  and later alarms where both alarm (sign test).
- **Secondary.** The same over all 11 cases, where never alarming counts as
  later. PRR and GPS. Alarms standing when the FDA acted (exact McNemar test).
  The range from 6 to 23 false alarms. The new and old cases together.

The timing claim is **confirmed** if the HMM is earlier more often than later
with p below 0.05, **supported but not confirmed** if it is earlier more often
without that, and **not supported** otherwise.

## Known risks

- Eleven cases is few. If both methods alarm on six, the HMM must win all six
  to reach p below 0.05. A result that is not significant says little.
- Two pairs share tofacitinib.
- Denosumab is also sold as Xgeva for cancer, and the search cannot separate
  the two.
- Levocetirizine reports are few. Most of the FDA's cases were on cetirizine.
- Some warnings were known from trials before approval, so an early alarm does
  not mean the risk was discovered in the reports.

Whatever the outcome, it is reported.

## Added after the download, before the run

The counts come from the same openFDA release as the committed snapshot
(2026-10-28), but the API returned monthly totals that differ from it by up to
1.5%. Every pair uses the committed totals, so that all share one background.
