# Analysis plan for the walk-forward replay

Written and committed before the walk-forward replay was run on the cases.
The design below was fixed using only run times and the number of tuning
pairs available at each date, not any result on a case.

## Why

In the main replay each score uses past reports alone, but the HMM parameters
and the matched thresholds are fitted once on tuning controls over the whole
window. This replay removes that hindsight.

## Design

- Window: 2004-01 to 2019-12 in months, all 40 cases, case drugs held out of
  tuning. The same data as the `extended_monthly` replay.
- Burn-in: the first 12 months supply data only. No method can alarm before
  2005-01.
- For every month `t` from 2005-01, using data up to the end of `t - 1` only:
  - tuning pool: tuning-half control pairs whose drug has at least 100 reports
    by then;
  - Baum-Welch on that pool, started from the same monthly prior as before;
  - each method's threshold set so that at most 10% of the pool's negative
    controls had alarmed by then.
- A method alarms in month `t` when its score at `t` reaches that threshold.
- Reference: the same table with settings fitted once on the whole window and
  the same burn-in, so the only difference is when the settings were learned.

## What is reported

For both versions, on the 39 evaluable cases:

- **Primary.** HMM (Baum-Welch, level) against BCPNN: lead time on cases where
  both alarm (sign test), and whether an alarm was standing when the FDA acted
  (exact McNemar test).
- **Secondary.** The same against PRR and GPS.
- **Check on fairness.** The share of held-out negative controls that ever
  alarm under each method. Thresholds that change every month need not
  deliver 10%, and a method that alarms more often will also alarm sooner.

Whatever the outcome, it is reported.

## Added after the first run

The first run showed that the false-alarm rates had drifted apart under
walk-forward thresholds. I then changed the script to save each held-out
control pair's outcome and to compare false alarms pair by pair with an exact
McNemar test. That test was not planned. The second run reproduced every
number of the first.
