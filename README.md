# Knowing When We Knew

When did FDA adverse event reports first show a drug safety problem? This repo treats that as sequential inference. Each drug and event pair gets a two state hidden Markov model over its report counts, and the filtered belief is the alarm. It is compared with the screening methods regulators use, in a replay of FDA reports from 2004 to 2019 against 39 dated FDA safety actions.

The HMM, Baum Welch learning and value iteration are written from scratch. This was a final project for CS 5100, Foundations of Artificial Intelligence, at Northeastern in Fall 2026. The paper is [`report/report.pdf`](report/report.pdf).

## Web page

[`docs/index.html`](docs/index.html) shows all 64 cases from 2004 to 2019. Pick a drug to see its reports by month, when each method was in alarm, and when the FDA acted. It is one file and opens in any browser.

## Results

**Real cases.** 39 FDA actions, replayed month by month. Each method sees only the reports that had arrived by each date. Thresholds are matched so that 10% of negative controls ever alarm.

| | HMM | BCPNN |
|---|---|---|
| Alarm standing when the FDA acted | 11 | 10 |
| Alarmed first, in the 24 cases where both alarmed | 20 | 2 |

**Planted signals.** Extra reports were added from a random onset to 187 real negative control streams, 935 streams per effect size.

| Planted rise in the ratio | HMM detects | BCPNN detects | HMM alarms sooner by |
|---|---|---|---|
| +4 | 68% | 44% | 2.2 quarters |
| +9 | 92% | 80% | 3.5 quarters |

In both tables HMM is the learned model tuned by baseline level. In the second, a signal never detected counts as detected at the end of the window.

![Planted signals](results/figures/injection.png)

What this shows:

1. The HMM does not catch more real cases. That was the primary test, fixed before a second batch of 20 cases was downloaded, and it came out null.
2. It alarms sooner. Where both methods alarm, the HMM is first in 20 of 24 cases, by a median of two months. This was a planned secondary outcome. The second batch alone went the same way, 6 against 1, but is not significant by itself.
3. Tuning the belief threshold on negative controls fails. Confounded controls pile up evidence without limit, so a 10% false alarm rate needed log odds of 23 to 26. Tuning the baseline level works.
4. A planted doubling is found in about one stream in ten by every method, because thresholds that survive confounded controls need a ratio near 3.

Two patterns from the first 19 cases did not hold up in the second 20. The paper reports both.

**A baseline for each pair.** The paper's stated next step was to let the model learn each pair's own normal reporting rate, so the level threshold would no longer be needed. I built it ([`src/kwwk/baseline.py`](src/kwwk/baseline.py)) and tested it with the plan fixed before the run ([`data/reference/BASELINE_PLAN.md`](data/reference/BASELINE_PLAN.md)). It is not a better alarm.

| At 10% false alarms | Pair baseline HMM | HMM, level | BCPNN |
|---|---|---|---|
| Alarm standing when the FDA acted, of 39 | 3 | 11 | 10 |
| Held out positive controls found, of 86 | 8 | 21 | 28 |
| Held out negative controls that alarm, of 116 | 7 | 8 | 6 |
| Planted rise of +1 found | 16% | 11% | 9% |
| Planted rise of +4 found | 40% | 68% | 44% |
| Planted rise of +9 found | 63% | 92% | 80% |

It fits the tuning pool better than the plain HMM and finds more of the small planted signals than BCPNN (a gap of 7 points, 95% interval 1 to 13). Everywhere else it is worse: 3 standing alarms against 11 (exact McNemar p = 0.04), and where it and BCPNN both alarm it is first in 5 cases and later in 9.

The reason is the one in point 3. A constant baseline makes "safe" too narrow in a new way: the reporting ratio of a harmless pair drifts over 16 years, and the model reads the drift as a switch to risky. Left at a belief of one half it alarms on 88% of the held out negative controls, and matching 10% false alarms needs log odds of 17. A check added after the first run supports this. The 20 negative controls with the highest scores had ratios that moved by a median factor of 2.6 between the two halves of the window, against 1.4 for the rest. The learned settings are also unstable. The risky rate came out at 2.6 times the baseline on one half of the reference set and 1.3 on the other, where the plain HMM learns 3.4 and 3.9.

**Speed at equal false alarms.** A method that alarms more often also alarms sooner, so I lined the methods up at the same number of false alarms, with every setting learned from past data only ([`data/reference/SPEED_PLAN.md`](data/reference/SPEED_PLAN.md)). With 11 false alarms of 116 for each, the HMM is earlier than BCPNN in 16 of 24 cases and later in 1, by a median of 1.5 months (p = 0.0003). It stays ahead at every level from 5% to 20%. Against PRR, the simplest method, the lead is not clear: 8 earlier, 15 tied and 2 later (p = 0.11).

**Fresh cases, 2020 to 2026.** I then took every FDA Drug Safety Communication since 2020, kept the 11 drug and event pairs that fit the original rule, and fixed the test before downloading any counts ([`data/reference/FRESH_PLAN.md`](data/reference/FRESH_PLAN.md)). It does not confirm the lead. With the model frozen and 11 false alarms each, the HMM is earlier than BCPNN in 3 cases and later in 1, and BCPNN finds two cases the HMM misses. Running the replay to 2026 also weakens the lead on the original cases, from 18 earlier and 2 later to 14 and 6, because the HMM collects more late false alarms. The timing result is not settled beyond 2019.

**Unused cases, 2010 to 2019.** To test the lead on the original years, I went through the FDA's 265 announcements from 2010 to 2019 and found 25 pairs that fit the rule and that no analysis had used. The list and the test were fixed before the download ([`data/reference/OLDER_PLAN.md`](data/reference/OLDER_PLAN.md)). Here the lead is confirmed: with 11 false alarms each, the HMM is earlier than BCPNN in 9 of 13 cases, tied in 4 and later in none, by a median of one month (p = 0.004). It has limits. PRR mostly ties with the HMM (5 earlier, 10 tied). With settings fitted once on the whole window the lead is not clear (6 earlier, 2 later), and it is not clear when the replay runs to 2026 (7 earlier, 3 later).

**Comparing within the same illness.** Patients with one illness may report an event more often whatever they take, so I also compared each drug with other drugs used for the same illness ([`src/kwwk/illness.py`](src/kwwk/illness.py)), with the plan fixed before the download ([`data/reference/ILLNESS_PLAN.md`](data/reference/ILLNESS_PLAN.md)). It did not help. The HMM had an alarm standing in 9 of 39 cases, against 11 with the usual comparison. It found more of the small planted signals (31% against 20% for a rise of 2 in the ratio) and fewer of the large ones (60% against 68% for a rise of 4). Drugs for one illness often share a side effect: dabigatran's bleeding ratio fell from 14.7 to 1.3 once it was compared with other drugs for atrial fibrillation. My rule for finding a drug's illness was also wrong for some drugs that treat common illnesses, so this tests one version of the idea.

## How it works

1. **Data.** Quarterly and monthly report counts from the openFDA drug adverse event API, 2004 onward.
2. **Model.** Two hidden states, safe and risky, with a one way switch. The joint count is negative binomial around the count expected at the background rate. Forward filtering in log space, Baum Welch and Viterbi.
3. **Alarm.** A belief threshold, or a baseline level: the largest baseline at which the pair would still be flagged. Value iteration on the belief MDP shows the cost trade off any belief threshold implies.
4. **Baselines.** PRR, ROR, BCPNN and GPS, recomputed each period on the database as it then stood, plus CUSUM.
5. **Ground truth.** The OMOP reference set, 388 pairs split by drug into tuning and test halves and then swapped, and the 39 FDA actions. The tests for the second batch were written down before its counts were downloaded, in [`data/reference/ANALYSIS_PLAN.md`](data/reference/ANALYSIS_PLAN.md).

## Run

```bash
pip install -e ".[dev]"
pytest
python scripts/run_experiment.py     # primary replay, 2004 to 2010
python scripts/run_extended.py       # 2004 to 2019, and monthly steps
python scripts/run_simulation.py     # signals with a known onset
python scripts/run_injection.py      # signals planted in real controls
python scripts/run_crossfit.py       # cross fitted error rates
python scripts/run_sensitivity.py    # robustness checks
python scripts/run_prospective.py    # settings refit every month, about 30 minutes
python scripts/run_baseline.py       # a baseline for each pair, about 10 minutes
python scripts/run_speed.py          # timing at equal false alarms, about 1 minute
python scripts/run_fresh.py          # fresh cases, 2020 to 2026, about 1 minute
python scripts/run_older.py          # unused cases, 2010 to 2019, about 2 minutes
python scripts/export_page.py        # data for the web page, about 1 minute
python scripts/build_page.py         # writes docs/index.html
python scripts/run_illness.py        # same-illness comparison, about 1 minute
python report/make_figures.py        # figures for the paper
```

The counts are committed in `data/processed`. `scripts/fetch_data.py` downloads them again from openFDA in about 30 minutes with no key. It gets the current openFDA release, so new counts may differ from the committed ones. `scripts/fetch_illness.py` and `scripts/fetch_fresh.py` do the same for the same-illness counts and for the cases added later.

## Limitations

1. The cases are not a random sample of FDA actions. Several share a drug, and the exact tests treat them as independent.
2. In the main replay the learned parameters and matched thresholds were fit on tuning controls over the whole window. Only the scores are free of hindsight. A walk forward replay refits both every month from earlier data alone, after a 12 month burn in. The timing result holds: the HMM is first in 17 of 24 cases and later in 1, by a median of 1.5 months. But the false alarm rates drift apart. The HMM alarms on 20 of 116 held out negative controls and BCPNN on 13, so on its own that comparison is not fair. The plan was written before the run, in [`data/reference/PROSPECTIVE_PLAN.md`](data/reference/PROSPECTIVE_PLAN.md). The check at equal false alarms above settles it.
3. openFDA starts in 2004, so older signals are cut off.
4. Drugs are matched by name and events by hand picked term lists. Whether the FDA cited reports or a trial is a reading of its announcements.

## Data

Report counts are from openFDA. The OMOP reference set is from the OHDSI MethodEvaluation package.
