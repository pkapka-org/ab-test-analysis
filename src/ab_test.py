"""A/B test analysis with the rigour that matters, on a simulated experiment with a
KNOWN ground-truth effect (so the analysis can be checked against the truth, and the
power/variance claims are verifiable).

Covered, each a reasoned decision:
1. Right test: two-proportion z-test for a rate; Welch t-test for a continuous metric.
2. Power first: required sample size for a target MDE *before* running; post-hoc power.
3. Multiple metrics: Bonferroni vs Benjamini-Hochberg (FDR) when testing several guardrails.
4. CUPED: use a pre-experiment covariate to cut variance -> tighter CI / more power.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize, proportions_ztest

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

# ---- ground truth (what we simulate, then try to recover) ------------------
N_PER_ARM = 8000
P_CONTROL = 0.120
P_TREAT = 0.135            # true lift = +1.5 pp
REV_UPLIFT = 2.0          # true continuous uplift
SEED = 0


def simulate(seed=SEED):
    rng = np.random.default_rng(seed)
    conv_c = rng.binomial(1, P_CONTROL, N_PER_ARM)
    conv_t = rng.binomial(1, P_TREAT, N_PER_ARM)
    # pre-experiment covariate correlated with the continuous outcome (for CUPED)
    pre_c = rng.normal(50, 10, N_PER_ARM)
    pre_t = rng.normal(50, 10, N_PER_ARM)
    rev_c = 0.6 * pre_c + rng.normal(20, 8, N_PER_ARM)
    rev_t = 0.6 * pre_t + rng.normal(20 + REV_UPLIFT, 8, N_PER_ARM)
    return dict(conv_c=conv_c, conv_t=conv_t, pre_c=pre_c, pre_t=pre_t,
                rev_c=rev_c, rev_t=rev_t)


def two_proportion_test(c, t):
    succ = np.array([t.sum(), c.sum()])
    nobs = np.array([len(t), len(c)])
    z, p = proportions_ztest(succ, nobs)
    lift = t.mean() - c.mean()
    se = np.sqrt(t.mean() * (1 - t.mean()) / len(t) + c.mean() * (1 - c.mean()) / len(c))
    return {"lift_pp": round(lift * 100, 3), "z": round(z, 3), "p_value": round(p, 5),
            "ci95_pp": [round((lift - 1.96 * se) * 100, 3),
                        round((lift + 1.96 * se) * 100, 3)]}


def required_sample_size(p0, mde, alpha=0.05, power=0.8):
    eff = proportion_effectsize(p0 + mde, p0)
    n = NormalIndPower().solve_power(effect_size=eff, alpha=alpha, power=power,
                                     alternative="two-sided")
    return int(np.ceil(n))


def achieved_power(p0, p1, n, alpha=0.05):
    eff = proportion_effectsize(p1, p0)
    return round(NormalIndPower().power(effect_size=eff, nobs1=n, alpha=alpha,
                                        alternative="two-sided"), 3)


def welch_t(c, t):
    s, p = stats.ttest_ind(t, c, equal_var=False)
    return round(t.mean() - c.mean(), 3), round(float(p), 6)


def benjamini_hochberg(pvals, alpha=0.05):
    p = np.asarray(pvals)
    m = len(p)
    order = np.argsort(p)
    thresh = (np.arange(1, m + 1) / m) * alpha
    passed = p[order] <= thresh
    k = np.where(passed)[0].max() + 1 if passed.any() else 0
    reject = np.zeros(m, dtype=bool)
    if k > 0:
        reject[order[:k]] = True
    return reject.tolist()


def cuped(y_c, y_t, x_c, x_t):
    """Adjust the metric by its pre-experiment covariate: Y' = Y - theta(X - E[X])."""
    y = np.concatenate([y_c, y_t]); x = np.concatenate([x_c, x_t])
    theta = np.cov(y, x)[0, 1] / np.var(x)
    xbar = x.mean()
    yc_adj = y_c - theta * (x_c - xbar)
    yt_adj = y_t - theta * (x_t - xbar)
    var_reduction = 1 - (np.var(np.concatenate([yc_adj, yt_adj])) /
                         np.var(np.concatenate([y_c, y_t])))
    _, p_raw = stats.ttest_ind(y_t, y_c, equal_var=False)
    _, p_adj = stats.ttest_ind(yt_adj, yc_adj, equal_var=False)
    return {"theta": round(float(theta), 3),
            "variance_reduction_pct": round(float(var_reduction) * 100, 1),
            "p_raw": round(float(p_raw), 6), "p_cuped": round(float(p_adj), 6)}


def main():
    d = simulate()
    # 1. primary proportion test
    prop = two_proportion_test(d["conv_c"], d["conv_t"])
    # 2. power / sample size
    n_needed = required_sample_size(P_CONTROL, mde=0.015)
    power = achieved_power(P_CONTROL, P_TREAT, N_PER_ARM)
    # 3. multiple guardrail metrics (simulate 5; only the real one should survive FDR)
    rng = np.random.default_rng(1)
    guardrails = [prop["p_value"]] + [
        two_proportion_test(rng.binomial(1, 0.2, 4000),
                            rng.binomial(1, 0.2, 4000))["p_value"] for _ in range(4)]
    bonf = [bool(p <= 0.05 / len(guardrails)) for p in guardrails]
    bh = benjamini_hochberg(guardrails)
    # 4. CUPED on the continuous metric
    cup = cuped(d["rev_c"], d["rev_t"], d["pre_c"], d["pre_t"])
    rev_lift, rev_p = welch_t(d["rev_c"], d["rev_t"])

    report = {
        "ground_truth": {"true_lift_pp": round((P_TREAT - P_CONTROL) * 100, 1),
                         "true_rev_uplift": REV_UPLIFT},
        "primary_proportion_test": prop,
        "power": {"n_per_arm_used": N_PER_ARM,
                  "n_needed_for_1.5pp_mde_at_80pct": n_needed,
                  "achieved_power": power},
        "multiple_comparisons": {"p_values": [round(p, 5) for p in guardrails],
                                 "bonferroni_reject": bonf,
                                 "benjamini_hochberg_reject": bh},
        "continuous_metric": {"welch_lift": rev_lift, "welch_p": rev_p},
        "cuped": cup,
    }
    (RESULTS / "ab_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
