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

## Result

By the rule above the timing claim is supported but not confirmed. With 11
false alarms of 116 for each method, on the 11 fresh cases:

| HMM (Baum-Welch, level) against | Both alarm | Earlier | Tied | Later | p |
|---|---|---|---|---|---|
| BCPNN | 5 | 3 | 1 | 1 | 0.63 |
| GPS | 5 | 3 | 1 | 1 | 0.63 |
| PRR | 5 | 0 | 4 | 1 | 1.00 |

- The three leads are one or two months: ferric carboxymaltose, denosumab and
  lecanemab. The HMM was more than seven years later on clobazam.
- Over all 11 cases it is even, 3 earlier and 3 later. BCPNN found two that the
  HMM missed, avacopan and levocetirizine.
- An alarm was standing when the FDA acted in 5 cases for the HMM and 6 for
  BCPNN. No method found lorcaserin, fezolinetant or either tofacitinib pair.
- With 14 to 23 false alarms allowed, the HMM was earlier in 5 cases and later
  in none (p = 0.06).
- Old and new cases together, over the window to 2026: 17 earlier, 7 later
  (p = 0.06).

## Added after the run

The old cases did worse here than in the speed check: 14 earlier and 6 later
(p = 0.12), against 18 and 2. To see why, I ended the replay at different
dates. This was not planned (`fresh_horizon.csv`).

| Replay ends | Earlier | Later | p |
|---|---|---|---|
| 2019-12 | 18 | 2 | 0.0004 |
| 2021-12 | 17 | 2 | 0.0007 |
| 2023-12 | 17 | 2 | 0.0007 |
| 2026-09 | 14 | 6 | 0.12 |

- Ending in 2019 gives the speed check's numbers, so the two scripts agree.
- The lead shrinks because the HMM collects more false alarms late. Keeping the
  2019 thresholds, its count goes from 11 to 19 by 2026, against 11 to 16 for
  BCPNN. Holding it at 11 needs a stricter threshold, which delays every alarm.
- Over the window to 2026 the lead is clear when at least 13 false alarms are
  allowed, and mostly not when 7 to 12 are.

So the lead depends on the length of the replay and on how strict the false
alarm limit is. It should be stated for 2004 to 2019, with this caveat.
