# Is there an exact answer for the joint models? A first look

Model: a marker with a path linear in its own parameters `b ~ N(mu, D)`, read
with normal noise; a life with the hazard `h0(t) exp(gamma'z + zeta w(t)'b)`.
For `WeibullJointPH`, `w(t) = (1, t)`. `reduced.py`, `tried.py` and
`curve_and_held.py` are the trials (they need jax; not part of the package).

## 1. No formula in general

Take the simplest case that is not one of those below: only the intercept
varies, an Exponential life, no readings. An item's survival is

    phi(x) = E exp(-x e^(sZ)),   Z standard normal,   x = lambda t,

the Laplace transform of a lognormal variable. It has every derivative at 0
from the right, `phi^(k)(0) = (-1)^k e^(k^2 s^2 / 2)`, so its Taylor series
there has coefficients of the size `e^(k^2 s^2 / 2) / k!`. By a theorem of
Maillet (1903) a power series that solves an algebraic differential equation
has coefficients of at most `K (k!)^m` for some `K` and `m`. These grow faster
than any such bound for `s > 0`. So `phi` solves no algebraic differential
equation. Every function made of powers, exponentials, logs, `erf`, incomplete
gammas, Bessel and hypergeometric functions with fixed parameters, by sums,
products, quotients, composition and integration, solves one. So `phi` is none
of them, as a function of `x`.

What this does not say: that the maximum has no formula on some special data.
Maillet's theorem is quoted from memory; check it before it goes on a page.

**Cases that do come apart**

| Case | What is left |
|---|---|
| No effect of the marker (`zeta = 0`) | A linear mixed model and a PH fit, apart. With all items read at the same ages the first has closed forms (where its `D` is positive), else a small search |
| Nothing varies between items | A regression line, and a PH fit with a known covariate that changes with age |
| Hazard on the slope of a line, or on the value with only the intercept varying | `H = e^(zeta b) J`, `J` known: the lognormal shared frailty with groups of one. One integral, `lognormal_log_integral` of the frailty models, with its nodes in closed form |
| Exponential life | The integral over age is a formula; the one over the paths stays |

Two other models have an exact likelihood (from memory, not checked): a hazard
that *adds* the marker, `h0(t) + zeta w(t)'b` (all is normal, but the hazard
can be negative), and a probit chance of failing in each period (normal
distribution functions). They are other models, not this one solved.

## 2. What is exact inside

**The readings integrate out.** `b` given an item's readings is normal with
mean and covariance in closed form. A failure's factor `exp(zeta w(T)'b)`
moves the mean by `zeta V w(T)`, leaves the covariance, and gives a factor in
closed form. What is left is `E exp(-H(T | b))` over that normal: a smooth
function between 0 and 1. Its nodes are written down, not searched for.

This holds for any path linear in the varying parameters (lines, splines,
several markers), for the links on value, slope, area, weighted area and lag,
for covariates and for failure modes that are known. It does not hold for
paths that are not linear in them. For the accelerated model only the readings
part does. Late entry and right truncation divide by an integral over the
population's paths, which are wider spread: it needs more nodes (not tried).

**Concave in most parameters.** Hold `zeta`, `D` and `sigma`. The log of an
item's integrand is linear terms, less `int exp(a + (beta - 1) log s + gamma'z
+ zeta w(s)'b) ds`, less squares of `y - X b` and of `b - mu`: jointly concave
in `b`, `mu`, the covariates' shifts, `gamma`, `beta` and the level `a` (of
`h0 = exp(a) t^(beta-1)`). Integrating `b` out keeps that (Prekopa). So for
failures and running units the likelihood has no second peak in all of these
together. Outside are the effect, the three numbers of `D` and `sigma`: 5 of 9.
Seen on 1,926 random points. (Not claimed for intervals, late entry or
truncation.)

**An EM step** has closed forms for `mu`, `D`, `sigma` and the level, given
the nodes. Not needed: Newton below takes fewer steps.

## 3. Newton

With slopes and second slopes. The spreads are written `b1 = mu1 + l11 u1`,
`b0 = mu0 + l01 u1 + l00 u0`: a spread of 0 and a correlation of 1 or -1 are
then inside the range and the likelihood is smooth there. (By log spreads and
`atanh` of the correlation, 1, 11 and 17 fits in 100 ran off to such an edge.)
A bound solves "likelihood at its level, slopes in the others 0" (Venzon and
Moolgavkar 1988); a bound of a function solves "its slopes a multiple of the
likelihood's".

Three samples of 40 items, 9 parameters, one thread:

| | Here | Package |
|---|---|---|
| Fit | 8 to 10 evaluations, 15 to 17 ms | 0.2 to 0.3 s, the same to 6 decimals |
| Both ends of `marker_effect` | 10 evaluations, 17 to 22 ms | 14 to 19 s, the same to 8 decimals |
| Both ends of S(3) and S(6) (one sample) | 18 evaluations | 22 s, the same to 8 decimals |
| `marker_effect`, a fit with correlation 1 | 10 evaluations | 103 s, the same to 8 decimals |

An evaluation is the likelihood with all slopes and second slopes: 1.7 ms by
compiled jax (compiling, some seconds, is not counted). The package has no jax:
the second slopes would be written by hand, or be differences of slopes.

100 samples each, 15 x 15 nodes:

| Items, effect | Fits that ended | Both ends | Evaluations, median (most) |
|---|---|---|---|
| 40, 0.4 | 99 | 99 | 9 (12), 10 (10) |
| 20, 0.4 | 100 | 99 | 9 (15), 10 (13) |
| 40, 1.0 | 100 | 100 | 8 (44), 8 (16) |

The fit counted as not ended is the package's fit too; its slopes were 2e-3 for
the 1e-3 asked. The end not found (20 items, seed 1052, upper) is where the
best `l00` reaches 0 on the way: Newton from the Wald end lost it. A walk along
the profile is needed as a fallback. One start each: a second peak in the 5
other parameters was not looked for.

## 4. The nodes

Error of the log-likelihood of 40 items, by nodes a side, written down as above
(no search for the peak):

| Effect, noise | 5 | 7 | 9 | 15 | 25 |
|---|---|---|---|---|---|
| 0.4, 0.3 | 3e-13 | 3e-13 | 3e-13 | 3e-13 | 3e-13 |
| 1, 0.3 | 5e-10 | 5e-13 | 4e-13 | 4e-13 | 4e-13 |
| 1, 1 | 7e-06 | 5e-08 | 1e-09 | 3e-13 | 3e-13 |
| 3, 0.3 | 2e-02 | 1e-03 | 1e-04 | 3e-07 | 8e-11 |
| 3, 1 | 2e-02 | 1e-02 | 3e-03 | 9e-05 | 5e-07 |

So at an effect of 3 more nodes are needed, or the peak after all; two rules
that agree say which.

Nodes held at the estimate, 7 a side, at the 95% ends of three samples: the
ends of the effect and of the shape are right to 5e-12. Those of the spreads
are off by up to 2e-2 (15 a side: 2e-4). So holding is safe for the lifetime's
parameters here, and not for the spreads. Written down, they need no holding:
1e-12 at every end.

## 5. In the package's own likelihood, numpy only

The nodes written down are one linear solve with a function the package has
(`_mode_objective` with the survival left out), so they can be put into its
likelihood as it is (`in_package.py`). They are nodes for the same integral:
the likelihood is the same, the error of the grid another. Against a finer grid
(the conformance suite's data, 40 or 80 items; the worst of 5 points at 1 and 2
standard errors):

| Model | At the fit: today, written (7) | 1 se | 2 se | 2 se, written, more nodes |
|---|---|---|---|---|
| value | 1e-10, 4e-12 | 4e-09, 4e-10 | 9e-09, 3e-08 | 15: 6e-14 |
| slope | 9e-07, 3e-06 | 3e-05, 2e-04 | 5e-04, 4e-03 | 15: 4e-05 |
| area | 6e-14, 0 | 1e-13, 1e-13 | 2e-11, 5e-07 | 15: 1e-13 |
| value and slope | 5e-11, 2e-11 | not read (a nan) | 9e-07, 6e-06 | 15: 2e-11 |
| lag | 2e-11, 6e-12 | 8e-10, 3e-10 | 5e-08, 1e-06 | 15: 8e-13 |
| diagonal | 7e-11, 4e-12 | 1e-08, 7e-09 | 1e-06, 9e-05 | 13: 1e-07 |
| spline | 1e-10, 4e-12 | 2e-08, 8e-09 | 3e-06, 1e-03 | 13: 1e-07 |
| AFT (readings alone) | 5e-11, 5e-11 | 7e-10, 1e-09 | 3e-10, 3e-10 | 13: 6e-14 |
| late entry | 4e-08, 3e-08 | 1e-06, 5e-07 | 3e-04, 2e-04 | 13: 2e-06 |
| intervals | 2e-10, 2e-10 | 5e-09, 8e-09 | 3e-08, 3e-08 | 13: 1e-10 |
| two causes | 3e-09, 1e-09 | 2e-08, 2e-08 | 5e-08, **3e-01** | 13: 1e-05 |
| AFT, two causes | 1e-09, 1e-09 | 9e-09, 2e-08 | 2e-09, 2e-09 | 13: 2e-13 |
| two markers | 4e-11, 4e-12 | 5e-09, 2e-09 | 2e-08, 2e-05 | 9: 9e-07 |

Near the fit as good as today's; further out sometimes far worse, so a check is
needed. The package has one: how far the grid of 5 is from that of 7.

**The nodes alone save little** (`swapped.py`: today's search, the nodes
written down where 7 and 5 agree to 1e-4). `param_cb` and `cb`: value 40 to 18
s, 18 to 12 s; two causes 101 to 103 s, 33 to 29 s. The ends agree to 4e-8. One
likelihood and its slopes are 3 to 5 times quicker (two markers' slopes 1.8),
but the rest of the search's time stays.

**Newton is what saves** (`newton_in_package.py`): slopes by autograd with the
nodes held, second slopes by differences of them.

| `marker_effect`, both ends | Here | Today | Apart |
|---|---|---|---|
| value | 1.4 s | 34 s | 1e-8 |
| AFT | 2.0 s | 54 s | 1e-11 |
| two causes | 4.1 s | 119 s | 4e-8 |
| spline | 8.2 s | 141 s | 1e-8 |
| two markers | 37 s | 322 s | 1e-8 |

Three ran at once, on 4 cores. 6 or 7 evaluations an end. The weighted area
and late entry failed in this trial: Newton stepped to where there is no
likelihood. It has no such guard, nor one for a fit on an edge.

## 6. In the package: `joint/_newton.py`

`param_cb`, `cb` (and so `quantile_cb`) with `method="lr"` ask Newton first and
today's search where it hands over. The likelihood is today's, so no fit, AIC or
label changes. What it needed beyond section 5:

- The spreads by the entries of their triangular factor, and the life by its
  shape and the log level of its hazard (`beta (log t - log alpha)` at a middle
  age). In `alpha` the region of the area links is a crescent, and the steps
  did not settle on it.
- Second slopes at every end. A fit with a correlation of 1 can have an end that
  leaves that edge to both sides, and the steps stay on it by symmetry.
- Where a spread may be 0, its correlations may be anything: their bounds are -1
  and 1. The steps came to an end at -0.66 (today's search: -1).
- A look at the region along each axis. Of 15 items at 99% it went out 1.98
  times as far as a parabola's, and the steps missed a second branch of the
  profile (2.0934 for 2.1887; today's search finds it). Past 1.5 it is today's
  search that answers. With 25 items and more it was below 1.4.
- A look for another branch (`_no_other_branch`). Where the end is aside of
  straight out from the estimate, the target is held just beyond the end and
  the steps go downhill, from straight out and from the other side of it. If
  they come to a place in the region, the end is not the first crossing of the
  profile, and the search is asked. On seven models of the conformance suite
  none of 172 ends changed or was handed over by it, and the time is the same
  to a fifth (`other_branch_cost.py`).

Trials, seeds fixed before the first run:

| | |
|---|---|
| Against today's search (`trial_against_search.py`), several versions of the code in turn | 48 bounds that both gave, all within 1e-6; today's was stopped after 200 s on others |
| Against a constrained optimiser from 3 or 6 random starts (`trial_further_out.py`), the last version | 187 ends, 15 to 25 items, 95% and 99%: none with anything further out. Before the look along the axes: 1 in 356 |
| Made-up wavy regions in two dimensions (`made_up_regions.py`) | 700: 2 short ends and silent (numbers 286, 463), 8 handed over. With the look for another branch: 0 short, 10 handed over |
| 3,000 more, other seeds (`made_up_regions_again.py`), against the first crossing of the profile on a grid | 2 short and 25 handed over; without that look 5 and 22; today's search 7 short, silent. The 2 are short in today's search too, by the same |

Seconds on the conformance fits, one thread, one other program running, today |
new: `param_cb` of the marker's effect 34 | 2.2 (value), 35 | 3.4 (AFT), 75 | 5.6
(two causes); `cb` 10 | 3.6, 9 | 3.3, 17 | 5.2; `quantile_cb` 62 | 20 and 83 | 40.

Handed over: Laplace's approximation; a fit that is not "verified" or "not
proven"; one beside which a higher likelihood is met; regions far out along an
axis (small samples at high levels); steps that do not settle.

## 7. A fading exposure (`weight=("exponential", 180)`)

This model's likelihood was the dearest: two thirds of its bounds' time went to
the ages and weights of the fading area, worked out again for every node at
every likelihood although they depend on neither. Kept, and worked out once for
the ages there are, the sums are the same to the last bit: `b` 36 s to 11 s,
`sd_noise` 21 s to 4 s (one thread, alone).

`weighted_against_search.py` (two at a time), Newton against the region search:

| | Newton | search | seconds |
|---|---|---|---|
| `sd_noise` | 0.35909, 0.41703 | same to 9e-11 | 8, 484 |
| `b` | 0.0020322, 0.0032736 | same to 6e-8 | 11, 450 |
| `coef_0` | -0.26164, 1.30609 | same to 4e-10 | 9, 529 |
| `cumulative_effect` | 0.0041113, **0.0110651** | 0.0041113, **infinite** | 26, 670 |

The infinite end is wrong, and not by the definition only: the region closes on
that side for good. Half the deviance with the effect held and all else free
(`effect_of_a_fading_exposure.py`, the lowest from four starts; the critical
value is 1.9207):

| Effect | 0.01106 | 0.01108 | 0.013 | 0.02 | 0.03 | 0.05 | 0.1 | 0.3 | 1 |
|---|---|---|---|---|---|---|---|---|---|
| | 1.9143 | 1.9395 | 5.10 | 24.7 | 58.9 | 120 | 212 | 269.8 | 272.4 |

To 0.1 all four starts came to the same, at 0.3 three, at 1 one alone (so that
is only known to be no more than 272.4). Without bound it goes to a limit: an
item then fails when its exposure crosses a level, for which there is a closed
formula (`effect_without_bound.py`), and its least is 269.8 from nine starts. So
it does not come down again far out. On the way the baseline's shape falls from
0.40 to 0.

`alpha` and `beta` of this fit are left to the search: the steps do not settle
(`alpha` is estimated at 2.9e7 days: these 40 items do not tell it).

Fits of this model before and after, 16 items (two causes: the suite's data),
exponential and window weights: right, left and interval censored, late entry
(`tl`, and as `t`) and two causes have the same parameters, likelihood and
covariance to the last bit; right truncation the same first 12 likelihoods (its
fit takes too long). `fading_fits_to_the_bit.py`. Accelerated models take no
`weight`.

Another end that differs, met in a second reading of this code: a sample of 12
to 30 items, the lower 99% end of `corr_a_b`, Newton -1 and the search -0.8315.
Newton is right: with a likelihood written from the model alone and `sd_b` next
to 0, half the deviance is 2.926 at every correlation from -0.85 to -1 (the
critical value is 3.317).

## 8. What was left out, and what it would save

- The reduced likelihood (sections 2 to 4): one likelihood and its slopes 3 to 5
  times quicker, two markers' slopes 1.8. In today's search that made 40 s into
  18 and 18 into 12, and nothing with two causes. With Newton in place it was
  not measured; the bounds that take 2 to 6 s could at most follow the
  likelihood. Written in compiled code it is far quicker (both ends in 20 ms),
  but the package has none. Further out it needs more nodes, and a check.
- A fit by Newton: 8 to 10 evaluations where it was tried. Not tried in the
  package.
