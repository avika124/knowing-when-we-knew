# Analysis plan for the second batch of cases

Written and committed before any report counts for the second batch were
downloaded. Its purpose is to fix the comparison in advance, so that the
second batch is a test of what the first batch suggested and not a second
chance to find something.

## Cases

The second batch is twenty drug-event pairs (`"batch": 2` in `cases.json`).

Selection rule: an FDA safety communication between 2005 and 2019 that names a
specific adverse event for a drug first approved in 2004 or later, and whose
date I could confirm from the FDA's own page or a dated copy of it. The list
is not exhaustive. No pair was added or removed after its data was seen.

Each case is labelled by the evidence the FDA cited: spontaneous `reports`, or
a `trial` or study.

## What the first batch suggested

1. Under conventional rules, an alarm was standing before the FDA acted far
   more often when the FDA cited reports (8 of 10) than a trial (3 of 9).
2. With monthly steps and thresholds matched to 10% false alarms, the HMM
   tuned by baseline level had a standing alarm in more report-driven cases
   (7 of 10) than BCPNN (5 of 10).

## Tests on the second batch

Replay: 2004-01 to 2019-12 in months, all case drugs held out of tuning,
thresholds matched to 10% false alarms on the tuning negative controls.
Outcome for each case: was an alarm standing when the FDA acted.

- **Claim 1.** Share of report-driven against trial-driven cases with a
  standing alarm under each method's conventional rule (quarterly replay).
  Fisher's exact test, two-sided, for BCPNN.
- **Claim 2 (primary).** HMM (Baum-Welch, level) against BCPNN on the
  report-driven cases. Exact McNemar test, two-sided, on the discordant pairs.
- **Secondary.** The same comparison against PRR and GPS, and on all cases.
  The difference in lead time, in months, on cases where both methods alarm.

Results are reported for the second batch alone and for both batches pooled.
Whatever the outcome, both are reported.

## Also added, independent of the cases

- Cross-fitting: tuning and held-out halves of the reference set are swapped,
  so every control pair is scored out of sample once.
- The planted-signal experiment is run on both halves, with a bootstrap
  interval, resampling control pairs, for the difference between methods.
