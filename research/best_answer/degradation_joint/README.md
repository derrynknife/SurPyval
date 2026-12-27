# Degradation and joint models

Working notes. The arguments are in the modules' docstrings; this says what
each covers, what was tried, and what is open.

| Model | Is there a best answer? | Is the fit it? |
|---|---|---|
| `GammaProcess`, no stress, no increment of 0 | decided: none exactly where the increments are proportional to their steps | proven at every fit |
| the same with increments of 0 | decided | proven on request, 10 to 90 ms |
| `GammaProcess`, stress | decided, but where increments of 0 alone hold a stress's coefficient | proven on request with 1 or 2 stresses, most with 3; not with increments of 0 |
| `GammaProcess`, gauge | open | open |
| `WienerProcess`, stress | decided | one stress: every fit, 1 ms. Up to 3: on request |
| `DestructiveDegradation`, Normal, LogNormal, Logistic, Gumbel, GumbelLEV | decided | proven at every fit |
| the same, Weibull, LogLogistic | most data | at two times; more are open |
| the same, any other law | open | open |
| A unit's path, linear in its parameters | always | exact; unique unless a spline's bends are not held |
| Exponential, power path | always | on request |
| Michaelis-Menten, offset exponential | where it beats its limits | on request |
| Gompertz path | open | open |
| REML population of linear paths | yes | open |
| Joint models | refused: separation, one law, a marker without noise. Else open: only the lifetime's parameters can run off | open; see below |

## Two peaks

`two_peaks.py` finds gamma and Wiener samples of 3 to 7 increments with two
peaks in the coefficient of one stress. In some the search from no effect ended
on the lower one. A Wiener fit is now led to the higher by its proof, and a
gamma fit by a grid of 97 values.

## The integral of the joint models

`integral_error.py`: log-likelihood by the fit's 7 points a parameter less that
by 35.

| Effect of the marker | 30 items | 200 items |
|---|---|---|
| as fitted (-0.6 to 0.3) | below 2e-11 | 1e-12 |
| 1 | up to 1e-4 | 3e-6 to 3e-4 |
| 3 | up to 2e-3 | 6e-3 to 1e-2 |

At a weak effect the error is rounding. At a strong one it is far above the
1e-6 that "verified" allows. These are differences of two rules, and no bound:
a bound would need the integrand's 14th derivatives over the whole plane, for
every parameter value.

So a proof in the sense of "verified" is not possible with this likelihood.
What could be proven is a peak within `2 sqrt(e)` standard errors of the fit,
given a bound `e` on the error near it. Missing for that: the bound `e`, and
one on the third derivatives, to say that the likelihood is lower all round
and not only where it was tried.

`strong_effects.py`: a true effect of 3, 15 items read every 2 units of time with
noise 1, two seeds, 7 points a parameter against 21. All 8 fits warned.

| Fit, seed | -log-likelihood, 7 / 21 | `beta`, 7 / 21 |
|---|---|---|
| PH, 1 | 66.829 / 66.653 | 1.36 / 8.00 |
| PH, 2 | 84.078 / 83.803 | 9.53 / 46.9 |
| AFT, 1 | 67.670 / 66.788 | 19.9 / 17.8 |
| AFT, 2 | 84.029 (no finite maximum) / 84.335 | 512 / 73.6 |

## The count rules of the joint models

A joint fit asks for `q + 2` items with enough readings, and for as many failures
of each mode as it has parameters of its own. Both are rules of thumb: there is no
proof behind them. `count_rules.py` fits all the same (three samples a line, one
for a mode):

| Data | What the fits say |
|---|---|
| 3 items, all with enough readings | 2 "unverified", 1 "not proven" with `alpha` 2.6e6 |
| 10 or 20 items, 3 with enough readings | "not proven", ordinary numbers, three with a correlation of 1 or -1 |
| 10 items, 2 with enough | the same, one with a correlation of 1 and one of -1 |
| 20 items, 1 with enough | the start fails |
| a mode with 1 or 2 failures | "not proven", with a `beta` of 9 and 11 for one of the modes |

So few items make a fit run off, and few with enough readings among many need not.
These samples are too few to put another rule in its place.
