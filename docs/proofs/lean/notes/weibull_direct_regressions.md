# weibull_direct_regressions.rst in Lean

Read: READY at ee6976ceb

The files are `WeibullRegressionsTerms.lean` (what one unit adds), `WeibullRegressionsBowl.lean` (strictly convex functions and Newton's
steps), `WeibullRegressionsLook.lean` (how the steps end, and one look), `WeibullRegressionsUnits.lean` (the sum over the units) and
`WeibullRegressionsRows.lean` (the likelihood of the rows). All theorems are in the namespace `Surpyval.WeibullRegressions`.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| Lemma 1 | The slopes of `q` are `-ε`, `ε (z + ε - 1) > 0`, and a third one between `-z` and 1 times the second. | | `weibull_regression_third_slope` | `WeibullRegressionsTerms.lean` | |
| Lemma 2 | The second slope of a unit that failed between two ages has the three parts of the page, none below 0; it is 0 only where neither log hazard moves; `w` is concave. | | `weibull_regression_between_slopes` | `WeibullRegressionsTerms.lean` | |
| Theorem 1 | Minus the log-likelihood is convex; strictly, with one best answer at most, if the rows determine the unknowns; and if not there is no best answer or there are infinitely many. | Any rows, weights, no window; `WeibullPH` and `WeibullAFT` | `weibull_regression_convex`, `weibull_aft_none_or_many` | `WeibullRegressionsRows.lean` | |
| Newton's steps | The slope and second slopes that the steps are made of are those of minus the log-likelihood; the halving ends. | The same | `weibull_regression_steps_slopes`, `Bowl.Good.bowl_halving_ends` | `WeibullRegressionsRows.lean`, `WeibullRegressionsBowl.lean` | |
| Theorem 2 | From any start with a shape above 0 the steps go to the best answer; from some step on the whole step is taken, and each distance is at most a constant times the square of the one before. | The same, rows that determine the unknowns, a best answer, a failure at a known age or between two ages above 0 | `weibull_regression_newton`, `weibull_aft_newton` | `WeibullRegressionsRows.lean` | |
| Theorem 3, step (1) | No part of `H̄` falls faster than `e^(-Λ t)`. | The same rows | `Units.slow` | `WeibullRegressionsUnits.lean` | |
| Theorem 3 | One look: there is exactly one best answer, the log-likelihood is short of it by at most the number of the page, and each unknown is within `t*` times the root of its entry in the diagonal of `H̄⁻¹`. | The same rows, a positive definite `H̄`, `u ≤ 1/2`, `t* ≤ T` | `weibull_regression_look`, `weibull_aft_look` | `WeibullRegressionsRows.lean` | |
| Theorem 3, the series | The number is `λ̄² (1/2 + u/6 + u²/12 + ...)`, with the coefficient `1 / ((k + 1) (k + 2))` of `u^k`. | | `Bowl.offBy_series` | `WeibullRegressionsLook.lean` | |

## How the statements are put

- The likelihood is `phLogLik` of `Covariates.lean`. `aftLogLik` is new: the scale of a unit is `alpha e^(-gamma'z)`; `surv_aft` says that the chance
  to live longer than `x` is then `exp(-(x e^(gamma'z) / alpha)^beta)`. The unknowns `(b, a, g)` are `toLine alpha beta g`.
- A range that starts at the age 0 is a unit that had failed by its end, and a unit still running at the age 0 adds nothing (`kindOf`). The page leaves
  the second out.
- `Λ` in Theorem 3 is any number that is at least all that the page lists (`AtLeastListed`). The largest of them is one. `t* ≤ T` is
  `t* κ ≤ 1` for each `κ` that makes up `T` (`WithinT`).
- That the rows determine the unknowns (`RowsDetermine`) is the page's: both ages of a unit that failed between two. Theorem 3 does not ask for it, as it
  follows from a positive definite `H̄`.
- `|θ* - θ|` with `|h| = √(h' H̄ h)` is `len (leastHess rows θ)`. The last sentence of the theorem, on standard errors, is the last line of the statement:
  with no unit that failed between two ages `H̄` is `H`.

- The code takes its steps in other unknowns: the log ages about their middle and the covariates turned. Newton's steps with this halving are the same steps there.

## Tried against the package

On 198 random samples with one or two covariates, weights and all four kinds of row, at 1 to 30 places each: the log-likelihood of `WeibullPH` and
`WeibullAFT` agrees with `model.neg_ll` to 1e-12; `F`, its slope, `H` and `H̄` with `_look`, `_slope` and `_matrix` of `_direct_weibull.py` to 3e-14; and the
number of Theorem 3 with `_short_by`, which gave one in the same cases, to 4e-10 in 288 of 289 cases. In the other one the step was 1e-12 standard
errors long and the slope itself was at its rounding (1.8%). The steps as Lean has them ended at the fit's own log-likelihood in all 198.

## What was found wrong on the page

Nothing. The proof of Theorem 2 in Lean is another one (a compact set and the places that the steps come back to), so the numbers `0.45 m / M` and
`0.045` in the page's proof are not in Lean; they are in no statement. What the page says of rounding is of the program.
