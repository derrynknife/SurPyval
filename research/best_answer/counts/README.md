# Best answers of the count and promotion-time models

Working notes, not part of the package. The arguments themselves are in the
docstrings of the modules named here. Nothing in this folder is imported.

| Model | Data | Best answer exists? | Is the fit it? | Where |
|---|---|---|---|---|
| `Discretize(F)`, F a Weibull, LogNormal, LogLogistic, Exponential, Rayleigh, BirnbaumSaunders | any censoring, weights; zeros, limited share, a fixed parameter as F has them; windows for the Exponential and Rayleigh | F's tests on interval data | proven, as F on intervals | `fitters/count_rows.py` |
| `NegativeBinomial` | any censoring, weights, zeros | exactly when a member is above the Poisson and, with no count known to be past 1, the one-or-never law. Refused: complete data no more dispersed than a Poisson, flat data | proven, `r` free or fixed; some data with a single failure among units that ran long stay not proven, and so do weights in the millions | `_negative_binomial_maximum.py` |
| `NegativeBinomial` | late entry, right truncation or both; any censoring, weights | exactly when a member is above the best law at each edge (Poisson, log-series, `p = 0`, a share that never fails). Refused: every row allows the first value of its window, or every row the last | proven when asked (`maximum_check()`), `r` and `p` free | `_negative_binomial_windows.py` |
| `BetaGeometric` | the same, and late entry | the same with the Geometric. Refused: flat data | proven | `_beta_geometric_maximum.py` |
| `BetaGeometric` | windows that end, with late entry or not; any censoring, weights | exactly when a member is above the best law at each edge (Geometric, `a = 0`, `b = 0`, first or never). Refused: every row allows the first value of its window; every row running, or seen only as it failed and allowing a 1 | proven at the fit; long counts when asked | `_beta_geometric_windows.py` |
| `Hypoexponential`, two stages | any censoring, zeros | exactly when two rates are above the best Exponential; always on failures and running units | proven, but for rates some thousands apart (some hundreds with many failures), where the points run out | `_hypoexponential_maximum.py` |
| `PromotionTime(F0)`, F0 a Rayleigh, Gamma, LogNormal, InverseGaussian | failures, running units, zeros | exactly when the slope at the law with no ceiling is above 0; else refused | proven, with late entry too | `fitters/promotion_time_proof.py` |
| `PromotionTime(Weibull)` | the same | the same slope proves one; a search over the shapes proves none | proven, watched from new | the same |
| `Geometric`, all rows allow a 1 | any censoring | yes, at `p = 1` | exact | `Geometric_._mle_at_an_end` |
| `PO(DiscreteWeibull)` | any | covariates that separate the units are refused | **not possible by concavity**: two peaks, below | |
| `CustomDistribution` | any | not known | only given a declaration | `fitters/declared_concave.py` |

## Open

- `Discretize` of an InverseGaussian, Gompertz, GeneralizedGamma or
  ExpoWeibull, and of a Gamma until its proof for intervals is joined.
  Missing: a proof of the family on intervals. Whatever is added for them to
  `fitters/concave.py`, or as a family's `_ceiling_above_fit`, is taken over.
- `NegativeBinomial` with `p` fixed, `BetaGeometric` with `a` or `b` fixed. The
  chord ceiling should do: one number is left, and the bends are known. Not
  written. With `r` fixed and every count 1 the best `p` is 1, as for the
  Geometric, and the fit still says "unverified".
- Counts above 3,000 (a sum over every count below).
- That there is *no* maximum, for a `NegativeBinomial` or `BetaGeometric` on
  censored data that the present rules do not refuse: a ceiling can say that
  nothing is more than 1e-6 above the limit, not that nothing is above it.
  Missing: the sign of the slope at the limit and a bound on the profile's bend
  *upwards* beside it. The fit is held to the limit and says "no finite
  maximum".
- `Hypoexponential` with three stages or more. There is a maximum exactly
  where some member is above the best with one stage fewer (for three that is
  proven; for more, the best of one fewer is itself not). The proof that a fit
  is it is missing. With the mean rate taken out two
  numbers are left; the chord ceiling needs boxes for ranges. No second peak
  (but for the order of the rates) in 246 samples (`peaks_search.py hypo3`),
  which proves nothing.
- `PromotionTime` of a LogLogistic, BirnbaumSaunders, GeneralizedGamma or
  ExpoWeibull, of a Weibull with late entry, and with left censored rows or
  intervals.

## A difference of two convex functions

Every row of a `NegativeBinomial` in a window is a ratio of two sums with no
negative coefficient in `a = r (1 - p)` and `q = 1 - p`. So its log is a convex
function of `(log a, log q)` less another, and over a box it is at most the
first at a corner less a tangent of the second. No shape of the likelihood is
needed. That was found after the odds at a given `r` had failed: for `r` below 1
a late failure is not log-concave in them (second derivative 0.116 at `r =
0.01`, entry at 30), and in `log(1 - p)` a late unit still running is not.

About 1,000 boxes settle a fit whatever the sample's size. With late entry it
takes 19, 27 and 44 ms at 12, 300 and 5,000 units, where the fit takes 45 to 53:
over the fifth aimed at, so it is made by `maximum_check()`. Two thirds of it is
the last ten halvings around the fit, 16 boxes each time; a proof that the
likelihood is concave in a small box around it would save them.

Not proven, but so in all of 60 random samples with late entry: there is a
maximum exactly when the likelihood rises from the better of the two best edge
laws. From the Poisson it does where the mean of `y^2` over the rows is above
that of the fitted law in the windows.

The same holds of a `BetaGeometric`: its masses are products of `b + j` over
products of `a + b + j`, so each sum, on one denominator, is again a ratio with
no negative coefficient. What cancels between the two functions sets the
number of boxes: with the plain split a sample of 200 counts in a window of 900
was not settled in 20,000 boxes. With only as much of `log(a + b + j)` and
`log(b + j)` added on both sides as makes each piece convex on the box
(Theorem 28 (b), (c)) it takes 2 s, and 3,000 counts in a window of 200 take
0.14 s. The same can be done for the `NegativeBinomial`, whose proof is made on
request only because of its time.

Where each bound is computed (`_beta_geometric_windows.py`):

| Theorem | Function | What could differ |
|---|---|---|
| 26 (a), (b) | `gathers` | which rows say nothing (`says`) |
| 28: `k_j`, `K` | `_Square._low` | the corner of the box for each square; `K` only for `R <= 1/3`, never with `A = 0` in the box |
| 28: `log M`, `G`, their slopes | `_Square._convex`, `form` 0 and 1 | the trials of a set: `s..t` both counted |
| 28: the weights of `log h_j`, `Psi_j`, `log g_j`, `log A` | `_Square._convex`, `steps`, `parts`, `ups`, `of_a` | the signs; `C` for `sign = 1`, `W` for -1 |
| 29 (a), (b) | `_Square._whole` | the far side on an edge; -200 for minus infinity |
| 29 (c) | `_Square.corner` | `delta` at the largest `a`; the late rows entered at 1 |
| 29 (d) | `_over_every_law` | the fit's own value for a box on an edge |

## Two peaks of a `PO(DiscreteWeibull)`

Units with the covariate 2.9, 2.7, 2.1 and 2.3: found failed by 4, failed on
count 7, running at 3, found failed by 7. With `S(k) = 1 / (1 + e^(beta z)
(e^H - 1))` and `H = e^a k^b`, both of these are maxima, with a gradient below
1e-22 and three negative eigenvalues at 40 digits (`po_two_peaks_check.py`; with
intervals, Theorem 31, `po_two_peaks_enclosed.py`):

| a | b | beta | log-likelihood |
|---|---|---|---|
| -6.4557 | 3.7242 | 0.1422 | -3.315089 |
| -16.3965 | 5.1392 | 3.2229 | -3.394107 |

It was the one in about 1,350 random samples (`po_two_peaks_search.py`), and
the fit ends at the higher. A proof has to cover the baseline's `(a, b)` by
boxes: for a given baseline the log-likelihood is concave in the coefficients
(differences of a logistic distribution), and in `w = a + b log k` a survival
term bends down by at most `1 + H + H^2 / 4` whatever the coefficients are.
What is missing is a bound far out, where `a` falls and the coefficients make
up for it: the limit there is a log-logistic law.

## Rounding

`beta_tail_rounding.py` compares scipy's incomplete beta function with mpmath
at 40 digits: over 110,000 points it is within 5.1 units of the last place of
the terms' size. The proof allows 32.

## Three stages below two

Adding a stage that takes no time to the best two-stage law does not always
raise the likelihood: the slope was below 0 on some of 1,052 random samples.
On failures at 3.132, 3.491, 1.394, 4.695, 1.547, 3.488 and 0.139 the best two
stages have -13.44655, and a search for three ends at a peak with -13.45428.

## The count of distinct failures

Fits refused for "too few distinct values" that have a maximum: three stages
on failures `[4]` and units running at 2, 6 and 9; a `PromotionTime` of a
Weibull, Gamma or LogNormal on failures at 3 and 5 and two units running at 9;
a Gompertz given as a `CustomDistribution` on the first of these. Without the
count, the fits of the count and promotion-time models that run off say so by
themselves, but for a few that end on a level stretch as "not proven": these
warn of the few failures.
