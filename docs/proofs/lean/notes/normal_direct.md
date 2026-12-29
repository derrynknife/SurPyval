# normal_direct.rst

Read: READY at f73e97b17

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| Lemma 1 | With `h = φ(v)/Φ(v)` and `m = v + h`: `m > 0`, `ψ' = -h`, `0 < ψ'' = h m < 1`, `0 < m' < 1`, and the slope of `log ψ''` is between `-m` and 0. | - | `normal_up_to` | `NormalDirectLaw` | |
| Lemma 2 | The slopes of `f`, `p₁`, `p₂`, `e₁`, `e₂` where the two points move; the second slope of `f`; and `e₁, e₂ > 0`, `0 < s² ≤ e₁², e₂²`. | - | `normal_between_slopes`, `normal_between_bend`, `normal_between_sizes`; that `z̄` is the mean and `s²` the variance: `mid_is_mean`, `spread_is_variance` | `NormalDirectLaw` | |
| Theorem 1 | Minus the log-likelihood is convex in `(b, a)`, `b > 0`; strictly, with one best answer at most, where the rows determine the unknowns. | any rows, weights, no truncation | `normal_convex`, `normal_one_best`, `lognormal_one_best`; the page's words for "determine": `normal_determine_iff` | `NormalDirectRows`, `NormalDirectVerified` | |
| Theorem 2 | From any start with `b > 0` the halved Newton steps go to the best answer; from some step on the whole step is taken and each distance is at most a constant times the square of the one before. | any rows with a failure at a known age or between two, that determine the unknowns and have a best answer | `normal_newton`, `lognormal_newton` | `NormalDirectVerified` | |
| Lemma 3 | For a unit that failed between two ages the logs of its three weights fall by at most `5 M t` on a way of the length `t`, `12 M t ≤ log 2`. | one that failed between two ages | `normal_range_slow` | `NormalDirectRange` | |
| Theorem 3 | One look with `u = λ Λ ≤ 1/2` shows that there is one best answer, how far below it the log-likelihood is at the most, and how far off it is. | any rows, weights, no truncation | `normal_verified`, `lognormal_verified` | `NormalDirectVerified` | |
| Corollary 1 | The same with some ranges taken as still running at the first age or failed by the second: there is a best answer, and none is higher than by `g + δ`. | any rows, weights, no truncation | `normal_verified_far`, `lognormal_verified_far` | `NormalDirectVerified` | |

**The definitions.** A row is `SeenRow` of `LogisticSolved.lean` (`Seen` of `Definitions.lean` with a weight). The law is `normalChance` and `normalDens` of `NormalRegression.lean`. The unknowns are `θ = (b, a')` with `a' = -μ/σ`: the page has `a = μ/σ`,
the other sign, which changes no length and no bound. A row may have covariates, and the mean is then `m + κ'z`; the page is the case without any (`p = 0`). `Covers` asks of `Λ` that it is at least each of the numbers that the page's `Λ` is the largest of.
In Corollary 1 for the LogNormal the loosened rows are those on the logs of the ages.
For the LogNormal every age is above 0 (`AgesPos`): a unit known to have failed between the age 0 and an age `y`, which the package takes, is here the row "failed by `y`".

**The general parts** (`NormalDirectSteps`, `NormalDirectRate`, `NormalDirectLook`) are of any smooth, strictly convex function on a half space, `Fall`, and can be used for other pages: `Fall.Smooth.fall_newton_seq` (the halved steps get there), `Fall.Smooth.newton_ends` (whole steps
and squares), `Fall.Smooth.fall_look` (one look).

**Tried against the package.** On 400 random samples of 3 to 11 rows of all four kinds with counts, the log-likelihood, its slope, `H` and the gap of Theorem 3 of these definitions, written out in Python, were those of `sp.Normal`, `sp.LogNormal` and
`fitters/direct_normal.py` (to 1e-6 or better, the rounding of the plain formulas).

**Not theorems.** Which data have a best answer (Theorems 2 and 3 of `Proofs That a Fit Has a Solution`): Theorem 2 has it as its condition, Theorem 3 shows it. The code takes a range as one-ended where the density at its other end is below `e^-60` of that at the first, with the `H` of all the rows as
they are and without `δ`, which is below `n e^-59`: that is about rounding. So is all under "What rounding does".

**Found wrong on the page.** Nothing.
