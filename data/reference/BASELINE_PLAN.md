# Analysis plan for the pair-baseline model

Written and committed before the pair-baseline model was fitted to, or scored
on, any real report stream. The design was fixed from the model's definition
and from tests on simulated counts only.

## Why

The report names one next step: give each drug-event pair its own baseline
reporting rate inside the model, so that a pair that is stably high for an
innocent reason is handled by the model and not by a level threshold applied
afterwards. This plan tests that step. It adds one method. Every existing
method, table and figure is left as it is.

## Model

- Each pair has a constant hidden baseline `c`, the ratio of its usual
  reporting to the background rate. `c` lies on the 193-point grid from 1/16
  to 64 that the level alarm already scans.
- Across pairs, `log c` is normal with mean `mu` and standard deviation
  `sigma`, cut to the grid.
- Safe months: NegBin(mean = c * E_t, shape k_safe).
  Risky months: NegBin(mean = c * rho * E_t, shape k_risky), with rho >= 1.
- The chain is the one in the main model: safe to risky is one-way.
- `mu`, `sigma`, `rho`, both shapes, the starting probability and the hazard
  are learned together by generalised EM on the unlabelled tuning pool, the
  same pool Baum-Welch uses. Start: mu 0, sigma 1, rho 2, shapes 4, starting
  probability 0.05, and the prior hazard of the replay. At most 200
  iterations.
- Score: the filtered log-odds that the pair is risky, with the baseline
  summed out. It uses reports up to the current period only.
- Alarm: the score reaches a threshold set, as for every method, so that 10%
  of the tuning negative controls ever alarm. The three-report minimum
  applies.

## What is run

1. The `extended_monthly` replay: 2004-01 to 2019-12 in months, all 40 cases,
   case drugs held out of tuning.
2. The planted-signal study: 2004Q1 to 2010Q4 in quarters, two folds, the
   same seeds as `run_injection.py`.

The script recomputes the existing methods alongside the new one. Their
numbers must match the published tables; if they do not, the run is wrong.

## What is reported

On the 39 evaluable cases, at matched false alarms:

- **Primary.** Pair-baseline HMM against BCPNN: lead time where both alarm
  (sign test), and whether an alarm was standing when the FDA acted (exact
  McNemar test).
- **Secondary.** The same two comparisons against HMM (Baum-Welch, level).
- **Fairness.** The share of held-out negative controls that ever alarm, with
  the bootstrap interval the other methods get, and a pair-by-pair exact
  McNemar test against BCPNN.
- **Planted signals.** Share found and delay at each effect size, with the
  gap to BCPNN and to HMM (Baum-Welch, level) and bootstrap intervals that
  resample source pairs.

## Known risk

A pair that is high from its first report looks the same as a pair with a
high baseline. The model can separate the two only through how unusual that
baseline would be. It may therefore find changes well and miss drugs that
were elevated before the data begins, which describes many of the real cases.

Whatever the outcome, it is reported.

## Added after the first run

The first run showed that the alarm threshold had come out at log-odds of 17
and that the model, left at a belief of one half, alarmed on most negative
controls. To explain that, I added a check that was not planned: for each
negative control, its peak score against how far its observed-to-expected
ratio moved between the first and second half of the window. Nothing in the
model, the alarm rule or the planned comparisons was changed after the first
run, and no variant of the model was tried.
