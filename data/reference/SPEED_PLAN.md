# Analysis plan for speed at equal false alarms

Written before any comparison at equal false alarms was computed. The
walk-forward results in the README were known.

## Why

The main result is that the HMM alarms before BCPNN. In the walk-forward
replay it was first in 17 of the 24 cases where both alarm and later in 1. But
it also alarmed on 20 of the 116 held-out negative controls against 13. A
method that alarms more often will also alarm sooner, so that comparison is
not fair. This one gives both methods the same number of false alarms.

## Design

- The walk-forward replay as published: 2004-01 to 2019-12 in months, a 12
  month burn-in, and settings learned each month from earlier data only. The
  learned HMM parameters are read from `prospective_settings.csv`.
- The published run aims for 10% false alarms on the tuning controls. Here
  that target is swept from 0.25% to 40% in steps of 0.25%, separately for
  each method.
- For a given number N, each method uses the largest target at which at most N
  of the 116 held-out negative controls ever alarm.
- At a target of 10% the sweep must give the published walk-forward numbers.
  If it does not, the run is wrong.

The held-out controls are used here to line the methods up, not to tune the
model. Both methods get the same treatment.

## What is reported

- **Primary.** HMM (Baum-Welch, level) against BCPNN at N = 11, the most that
  stays within 10%: earlier and later alarms on the cases where both alarm
  (sign test).
- **The whole range.** The same at every N from 6 to 23 (5% to 20%).
- **All cases.** The same count over all 39 cases, where a method that never
  alarms is later than one that does. This does not depend on which cases both
  happen to find.
- **Uncertainty.** A 95% interval for earlier minus later cases, from 2,000
  resamples of the control drugs, which moves the line-up, and of the case
  drugs.
- **Secondary.** PRR and GPS. The same with settings fitted once on the whole
  window, as in the main replay. The median date of the false alarms.

The timing claim:

- **holds** if the HMM is earlier more often than later at N = 11 with p below
  0.05, and earlier more often than later at every N from 6 to 23;
- **is weaker** if it is earlier more often at N = 11 but the rest fails;
- **fails** otherwise.

## Known risks

- Counts of false alarms move in whole pairs, so the methods can only be lined
  up to within a pair or two. The counts reached are reported.
- These cases have been analysed before, so this is a check on a known result
  and not a fresh test.

Whatever the outcome, it is reported.

## Result

The timing claim holds. The sweep gave the published walk-forward run at a
target of 10%. With 11 false alarms of 116 for each method, walk-forward:

| HMM (Baum-Welch, level) against | Both alarm | Earlier | Tied | Later | Median gap | p |
|---|---|---|---|---|---|---|
| BCPNN | 24 | 16 | 7 | 1 | 1.5 months | 0.0003 |
| GPS | 24 | 13 | 10 | 1 | 1.0 months | 0.002 |
| PRR | 25 | 8 | 15 | 2 | 0 months | 0.11 |

Against BCPNN the HMM was earlier more often than later at every N from 6 to
23, with p below 0.05 each time. Over all 39 cases it was earlier in 21
and later in 1. The interval for earlier minus later cases is 5 to 24. With
settings fitted on the whole window it was earlier in 18 and later in 2.

Against PRR the lead is not clear. The interval is -2 to 13. Over all 39 cases
the HMM was earlier in 12 and later in 2 (p = 0.01).

## Added after the run

The median false alarm of the HMM fell in 2005-03 and that of BCPNN in
2005-12, so I checked whether the HMM is simply quicker to alarm on every
pair. These checks were not planned. They use `speed_pairs.csv`, at N = 11 in
the walk-forward replay.

- On the 9 harmless pairs where both alarm, the HMM was earlier in 2, tied in 6
  and later in 1. That is a small number, but it shows no general head start.
- Its false alarms were shorter: 318 months in alarm over all harmless pairs,
  against 483 for BCPNN.
- Not every lead was useful. Of the 16 cases where the HMM was earlier, its
  alarm came before the FDA action in 10. In 11 of the 16 the lead was five
  months or less.
