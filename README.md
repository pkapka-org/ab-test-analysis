# A/B Test Analysis

Experiment analysis done with the rigour that actually protects a decision. Run on a
**simulated experiment with a known ground-truth effect**, so every claim (significance,
power, variance reduction) can be checked against the truth that produced the data.

## The reasoned decisions

1. **Right test for the metric** — a two-proportion z-test for a conversion rate; a Welch
   t-test for a continuous metric (unequal variances).
2. **Power first** — compute the sample size needed for the target minimum detectable
   effect (MDE) *before* running, and the achieved power afterwards. (Peeking early is
   what inflates false positives; the fix is deciding n up front.)
3. **Multiple metrics** — testing several guardrails at once inflates false positives;
   control it with **Bonferroni** (strict, controls any false positive) vs
   **Benjamini-Hochberg** (controls the false-discovery rate, more power).
4. **CUPED** — use a pre-experiment covariate to remove variance that has nothing to do
   with the treatment: `Y' = Y − θ(X − E[X])`, which is unbiased and tightens the CI.

## Results (truth: +1.5 pp conversion lift, +2.0 revenue uplift)

| check | result |
|---|---|
| primary lift (two-prop) | **+1.7 pp**, 95% CI [0.68, 2.72], **p = 0.0011** |
| sample size for 1.5 pp MDE @ 80% | **7,756 / arm** (used 8,000 → power **0.81**) |
| 5 guardrail metrics | only the real one survives **Bonferroni and BH**; 4 nulls correctly not flagged |
| continuous metric (Welch) | +1.82 (true +2.0), p < 0.001 |
| **CUPED** | **34.8% variance reduction** (θ = 0.60) |

The analysis recovers the injected effect, the power maths lines up with the n used, the
multiple-comparison controls reject only the true signal, and CUPED's variance cut is
real and verifiable.

## Run

```bash
pip install -r requirements.txt
python src/ab_test.py        # writes results/ab_report.json
```

## Tests

```bash
pytest -q
```

Cover Benjamini-Hochberg (strong signal only / all-null / all-tiny), sample size shrinking
with a larger MDE, and CUPED cutting variance with a correlated covariate but not with a
useless one.

## Honest limits

Simulated data is used *on purpose* — to verify the methods against a known answer. On a
real experiment you also need: a sanity/AA check and sample-ratio-mismatch test, a
pre-registered primary metric and MDE, sequential-testing corrections if you must peek,
and segment heterogeneity (an average effect can hide opposite effects in subgroups).
