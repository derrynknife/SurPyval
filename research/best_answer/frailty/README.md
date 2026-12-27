# Shared frailty in single-event models

Working notes, not part of the package. The arguments are in the docstrings of
`surpyval/univariate/regression/frailty/_variance_proof.py` (gamma, parametric,
with several causes), `_other_variance_proof.py` (lognormal and inverse
Gaussian, parametric), `_cox_variance_proof.py` (Cox gamma), `_cox_laplace.py`
(Cox inverse Gaussian and positive stable: existence) and
`MixedCoxEngine.best_single` (one random intercept: existence). Nobody but
their author has read them yet.

## The idea

With `nu = 1 / theta` and `phi` everything else,

    log-likelihood = C(nu) + J(phi, nu)

with `C` known and concave and `J` convex in `nu` at every `phi`, because an
integral of `exp(nu q)` is log-convex in `nu`. A maximum over `phi` of convex
functions is convex, so the profile is `C` plus a convex function `P`. `P` lies
below its chords. Solve at a few `nu`, and nothing between two of them is above
"chord + tangent of C".

This needs no concavity in `phi`, and no particular baseline. What it needs is
`P(nu)` from above at the ends, and that is easy where `J` is concave in `phi`.

| Frailty | C | convex in | J concave in phi where the hazard is log-linear |
|---|---|---|---|
| gamma | sum of log Gamma(D + nu) / Gamma(nu) | nu | yes, any censoring |
| lognormal | G/2 log nu | nu | yes, any censoring |
| inverse Gaussian | G/2 log nu; or G nu | nu; nu^2 | yes, any censoring |
| positive stable | none found | - | alpha <= 1/2, or no group with two failures |

"Log-linear": Weibull, Exponential, and the free jumps of a Cox baseline.

## Is there a best answer?

`phi` runs off in the same directions at every variance, 0 included. So the
question is the one without a frailty, plus `theta` at its end.

| Model | theta at its end |
|---|---|
| Cox, gamma | never best: the likelihood falls as log nu |
| Cox, inverse Gaussian | never best: finite limit (positive stable, alpha 1/2), approached from above, slope G in nu |
| Cox, positive stable | never best: falls as log alpha |
| Cox, one lognormal intercept (Laplace) | never best, but can fall as slowly as log log |
| parametric, inverse Gaussian | never best, as for Cox |
| Weibull or Exponential, the others | not best where P(0) is finite: always for the Exponential, for the Weibull unless the failures of every group are at its last age (or a covariate puts them there) |
| Weibull, failures at the end of every group, two together in one | **no maximum**: grows as b^(failures - groups with one). Refused |
| Weibull, one failure to each group, at its end | finite limit, a Pareto law for the gamma, a LogNormal for the lognormal. Not settled |

One group alone: no frailty is always best, whatever the law and the baseline
(`E[z^D exp(-z)] <= D^D exp(-D)`, with the level of the hazard free). It was
refused as "not identifiable"; it is fitted now.

With several causes the early failure has to be from each Weibull cause
itself: a cause that fails only at the end of its groups can run off although
another fails early.

## Two peaks

All small samples; the seeds are those of the tests.

| Model | Sample | Lower peak | Higher peak | Apart |
|---|---|---|---|---|
| Weibull, gamma | `[1, 315]`, 2 groups of 3 | theta 0.922 | 0 | 0.042 |
| Weibull, lognormal | `[21, 76]` | 2.61 | 0 | 0.053 |
| Cox, gamma | `[11, 260]`, 6 groups of 2 | 0 | 1.673 | 0.366 |
| Cox, lognormal | `[31, 182]` | 0 | near 2.2 | 0.072 |
| Exponential, gamma, late entry by groups | `[41, 40]`, 5 groups of 1 | 0.638 | 0 | 0.411 |

The fit returned the lower one in the first four. The search now compares.

**How often, on 50 to 500 units** (`two_peaks.py`, seeds 0 to 19 per design,
fixed first). Weibull with a gamma frailty, one covariate, 30% censored; 50, 100,
200 and 500 units, in groups of 2, 5 and 10, with a true variance of 0, 0.1 and
0.5: 36 designs of 20 samples. None of the 720 had two peaks. So for data like
these it is rarer than about 1 in 240 (the 95% limit for 0 in 720). The script
finds the two peaks of `[1, 315]`. A peak that is lower than one next to 0 by
less than the grid of 40 variances can show would be missed. Other families,
Cox, heavier censoring and variances above 0.5 were not tried at these sizes.

## The lognormal fit's 30 nodes

`nodes.py`: Weibull, 20 groups of 2 or 5, 20% censored, 4 seeds a row, seeds
fixed first. The largest difference from the proof's own integral, at the fitted
parameters; and how far the best variance moves, with the other parameters at
the best of the proof's integral (so not a refit by each rule).

| Fitted variance | Size | Fits | Log-likelihood, 30 / 60 / 120 nodes | Variance, %, 30 / 60 / 120 |
|---|---|---|---|---|
| 0.21 to 1.64 | 2 | 3 | 4e-8 / 2e-12 / 0 | below 1e-4 |
| 0.04 to 0.50 | 5 | 3 | 2e-12 / 4e-14 / 4e-14 | below 1e-4 |
| 0.69 to 1.23 | 2 | 3 | 7e-9 / 2e-13 / 1e-14 | below 1e-4 |
| 0.66 to 1.30 | 5 | 4 | 5e-10 / 3e-14 / 3e-14 | below 1e-4 |
| 2.66 to 5.43 | 2 | 4 | 1e-6 / 6e-9 / 7e-13 | 0.0005 / - / - |
| 1.91 to 3.04 | 5 | 4 | 1e-7 / 4e-12 / 6e-14 | below 1e-4 |
| 2.06 to 5.08 | 2 | 4 | 6e-7 / 5e-9 / 6e-13 | 0.0005 / - / - |
| 1.44 to 5.04 | 5 | 4 | 2e-7 / 9e-11 / 6e-14 | below 1e-4 |
| 7.65 to 10.8 | 2 | 4 | 2e-5 / 2e-7 / 1e-10 | 0.002 / - / - |
| 4.56 to 7.89 | 5 | 4 | 4e-6 / 5e-9 / 2e-12 | 0.0004 / - / - |
| 8.36 to 41.0 | 2 | 4 | 7e-5 / 3e-5 / 1e-7 | 0.084 / 0.0002 / - |
| 11.3 to 28.3 | 5 | 4 | 2e-4 / 3e-7 / 6e-10 | 0.005 / 0.0003 / - |

(`-`: below 1e-4.) By the limits set beforehand, 1e-4 in log-likelihood and 0.1%
in the variance: the first is passed only in the last row, variances of 11 to 28,
and the second in none of these 45 fits. It is passed further out: 2% at a
variance of 161 (below). For "verified" the limit is 1e-6, and 30 nodes pass
that from a variance of about 3. 60 nodes keep within 1e-6 up to about 10,
120 in every fit here.

## What is open

- **Late entry, `entry_selects="groups"`.** A group is divided by its chance of
  being kept, which adds `+nu log(1 + A / nu)`: convex in `phi` and concave in
  `nu`, so both halves of the argument are lost. Two peaks: above. The fit compares
  itself with no frailty only: sample `[41, 83]` has a third peak at 0.011,
  0.024 higher than the one at 0.191 that is reported.
- **Late entry, `"units"`, Weibull.** Convexity in `nu` holds. Concavity in
  `phi` is not shown for `H(x) - H(tl)`.
- **Intervals and left censoring.** Concave at each variance (Theorem 15), convex
  plus known over `nu` (Theorem 9a). What is left, and how it might go:
  - *A variance without end.* `P(0)` is infinite: a group with units still running
    only, or found failed only, has a likelihood that goes to 1 as its effect runs
    off, so the integral over `w` diverges. Such groups add at most 0 at any
    variance. The others add at most `log M_theta` plus the log of a finite
    integral, as in Theorem 3. That bounds the end for gamma and lognormal; the
    inverse Gaussian has its form in `mu = nu^2`.
  - *Next to 0.* With `l(w)` the log-likelihood of a group given its effect, the
    lognormal's slope in theta is `E[l'^2 + l''] / 2` given the data. An inspected
    unit has `l' = E[1 - t]`, `t` an exponential variable between `H(L)` and `H(R)`:
    between `1 - H(R)` and `1 - H(L)`. The gamma and the inverse Gaussian want a
    formula of their own. The plane at the best fit without a frailty bounds all
    variances at once, `l_0 + sum log E[u^(r_g)]`, but its slope at 0 is never
    below 0 for the lognormal: it loses `l''`, so it can't show that 0 is best.
  - *The integrals* have no closed form for the gamma either. Lemma 4's rule wants a
    bound on `|exp(-u A) - exp(-u B)|` in a strip.
  - *Existence*: which directions separate, with inspected units.
- **Gamma and LogNormal baselines.** The log of the cumulative hazard is not
  convex in the parameters. The convexity in `nu` holds, so a box proof would
  need boxes in the baseline's parameters only, at a few values of `nu`.
- **Positive stable, alpha > 1/2, a group with two failures.** For two failures
  the second derivative along the log hazard is `alpha^2 s (c / (1 + c s)^2 - 1)`,
  `c = alpha / (1 - alpha)`, which is above 0 for small `s`: not concave. No
  sample with two peaks at one alpha was found or looked for at length.
- **Cox, inverse Gaussian and positive stable**: existence only.
- **Laplace approximation** (`CoxMixedEffects`, Cox lognormal): `-1/2 log det`
  moves with the best effects and is neither convex nor concave. Existence for
  one random intercept only; more terms not looked at.
- **The lognormal fit's own integral** (30 Gauss-Hermite nodes) is off by more
  than 1e-6 in log-likelihood from a `theta` of about 3 with a few groups. The
  proof uses an integral of its own and then says that nothing is proven. The
  fitted `theta` is off too: 158.06 for 161.29 in one sample, 0.0004 lower. A
  better rule there would close this; `lognormal_log_integral` is shared with
  other models, so it was left.
- **Cox gamma, a group that fails before all others**: its effect runs off as
  `nu` falls to 0, `P(0)` is not bounded closely, and about 2% of small samples
  stay unproven.
