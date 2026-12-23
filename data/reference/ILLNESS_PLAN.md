# Analysis plan for the same-illness comparison

Written before any same-illness event count was downloaded. The rule for
choosing illnesses was set by looking at the recorded indications of ten
drugs. No event was looked up for them.

## Why

Every method here asks whether a drug's reports name an event more often than
reports for all other drugs do. Patients with a given illness may report the
event more often whatever they take. Of the 223 negative controls, 47 have at
least twice the expected reports over the full data. The matched thresholds
have to sit above such pairs, and that hides real signals. This plan changes
the comparison group and leaves the methods alone.

## Illnesses of a drug

From the 100 most common indication terms in reports that mention the drug,
received 2004 to 2019:

- Upper and lower case spellings of a term are merged.
- Terms that name no illness are dropped: unknown indication, exposure terms,
  prophylaxis, premedication, off label use, overdose, suicide attempt, drug
  abuse and ill-defined disorder.
- A term is kept if at least 2% of the drug's reports carry it and it is at
  least 10 times as common there as in all reports. A term outside the 100
  most common overall is given the count of the 100th, the largest it can be.
- At most five terms are kept, the most common first.

A drug with no such term keeps the comparison with all drugs.

## Illness factor

The comparison group is every report that carries one of those terms and does
not mention the drug. For each pair and period t:

    O(t) = reports of the event in the group, up to t
    E(t) = the number expected in the group, up to t, at the rate of all
           reports that do not mention the drug
    factor(t) = (O(t) + 5) / (E(t) + 5)

The background event rate at t is multiplied by factor(t). Only reports up to
t are used. The 5 pulls the factor towards 1 when the group is small. All of
the drug's own reports stay in, including those with no recorded illness.

Every method gets the same changed background. Nothing else changes: the same
pairs, split, learning, three-report minimum and 10% false alarm target.

## What is run

1. The `extended_monthly` replay, 2004-01 to 2019-12, 39 evaluable cases.
2. The planted-signal study, 2004Q1 to 2010Q4, two folds, with the same seeds
   as `run_injection.py`, so both comparisons see the same planted reports.

Each is run with the old and the new comparison. The old one must match the
published tables; if it does not, the run is wrong.

## What is reported

At matched false alarms:

- **Primary.** HMM (Baum-Welch, level), new comparison against old: cases with
  an alarm standing when the FDA acted (exact McNemar test).
- **Secondary.** Lead time where both alarm (sign test). Held-out negative
  controls that alarm and held-out positive controls found (exact McNemar
  tests). Planted signals found at each size, with intervals that resample
  source pairs.
- The same comparisons for PRR, BCPNN and GPS, and the HMM against BCPNN when
  both use the new comparison.
- **Did it do its job.** Negative controls with a ratio of at least 2, before
  and after, and the matched thresholds before and after.

It counts as an improvement only if more cases have a standing alarm and the
held-out false alarms do not rise with it.

## Known risks

- openFDA does not say which drug in a report was taken for which illness.
- Drugs for one illness can share a side effect. Comparing within the illness
  then hides a real signal.
- The group pools a drug's illnesses by how common they are in the database,
  not by how often the drug is used for each.
- The illnesses are chosen from the whole window, which is a little hindsight.
- These 39 cases have been analysed before, so this is not a fresh test.

Whatever the outcome, it is reported.

## Result

By the rule above it is not an improvement. The old comparison reproduced the
published tables. At matched false alarms, for the HMM (Baum-Welch, level):

| | All drugs | Same illness | p |
|---|---|---|---|
| Alarm standing when the FDA acted, of 39 | 11 | 9 | 0.50 |
| Held-out positive controls found, of 86 | 21 | 17 | 0.39 |
| Held-out negative controls that alarm, of 116 | 8 | 7 | 1.00 |

Where both alarm, the new comparison was earlier in 3 cases and later in 11
(p = 0.06). PRR, BCPNN and GPS also had fewer standing alarms with it. With
the new comparison for both, the HMM was earlier than BCPNN in 13 cases and
later in 4 (p = 0.05), against 20 and 2 with the old one.

Planted signals moved both ways. The HMM found more small ones: 16% against
11% for a rise of 1 in the ratio, and 31% against 20% for a rise of 2 (gap 10
points, interval 3 to 19). It found fewer large ones: 60% against 68% for a
rise of 4, and 86% against 92% for a rise of 9.

## Added after the run

These checks were not planned. They use `results/tables/illness_ratios.csv`
and were made to explain the result. No other version of the method was tried.

- Harmless pairs were not calmed overall. Of 214 with a joint report, 30 fell
  below a ratio of 2 and 23 rose to 2 or more. Benzonatate with renal failure
  went from 6.3 to 1.4, imipramine with renal failure from 1.4 to 8.8.
- Real signals shrank. The median ratio went from 5.6 to 2.9 for the cases and
  from 2.2 to 1.3 for the positive controls. Dabigatran with haemorrhage went
  from 14.7 to 1.3, because the other drugs for atrial fibrillation include
  anticoagulants that also cause bleeding. It is one of the two lost cases;
  the other is sitagliptin with pancreatitis.
- The rule for choosing illnesses fails for drugs that treat a common illness.
  Depression and hypertension are so frequent in the database that they rarely
  reach 10 times the usual share. Imipramine, an antidepressant, was given
  cataplexy and narcolepsy, probably from drugs taken alongside it. The ten
  drugs left without a group are nearly all for blood pressure. The result is
  about this version of the idea. A better rule would need cases that have not
  been looked at yet.
