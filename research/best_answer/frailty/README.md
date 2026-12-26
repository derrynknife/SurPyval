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

## What is open

- **Late entry, `entry_selects="groups"`.** A group is divided by its chance of
  being kept, which adds `+nu log(1 + A / nu)`: convex in `phi` and concave in
  `nu`, so both halves of the argument are lost. Two peaks: above. The fit compares
  itself with no frailty only: sample `[41, 83]` has a third peak at 0.011,
  0.024 higher than the one at 0.191 that is reported.
- **Late entry, `"units"`, Weibull.** Convexity in `nu` holds. Concavity in
  `phi` is not shown for `H(x) - H(tl)`.
- **Intervals and left censoring.** Both halves of the argument hold for gamma,
  lognormal and inverse Gaussian. Not coded: the integral has no closed form,
  and the bound next to a variance of 0 has to be written for it.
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
