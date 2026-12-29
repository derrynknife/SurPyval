# offsets_mixtures.rst in Lean

Read: READY at 31444eefe

Files `OffsetsMixtures*.lean`. "Any row" is an exact failure, a unit still running, one found failed by an age, and an interval,
with weights above 0 and ties.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Theorem 1 (a) | With the offset held the likelihood is that without one on the ages less the offset; a unit last seen running by the offset adds nothing | any row, any window | `offset_held`, `running_before_offset` | OffsetsMixturesHeld | |
| Theorem 1 (b) | With a known hazard ratio above 0 the log-likelihood is concave in the `(a, b)` of the first page | any row, no window | `known_ratio_concave` | OffsetsMixturesHeld | |
| After Theorem 1 | "So the other three statements are those of the family without the option": one best answer exactly where no single time explains every row, no other peak, and a climb converges to it | any row, no window | `known_ratio_one_best_iff`, `known_ratio_only_peak` (OffsetsMixturesHeld); `known_ratio_looked_iff`, `known_ratio_climb`, `known_ratio_climb_looked` | OffsetsMixturesRatio | Theorems 5 and 6 of the first page (the fit in hand) are in `FirstPageCeiling` for any concave function, so they need `known_ratio_concave` alone. `known_ratio_one_best_iff` asks for a failure or a range; running units and units found failed alone are `known_ratio_looked_iff` |
| After Theorem 1, BirnbaumSaunders | With a ratio it is concave in the coordinates in which it is without one | any row | `birnbaum_ratio_concave` | OffsetsMixturesHeld | |
| After Theorem 1, InverseGaussian | With a ratio of 1 or more the log-likelihood is concave in `p = √λ`, `q = √λ / μ` | exact, running | `inverse_ratio_concave`, `inverse_running_concave` | OffsetsMixturesInverseRatio | |
| Theorem 2 (a) | Exponential, Rayleigh: a highest point exactly where a unit was seen beyond the first failure, else no upper limit; it is the only peak | exact, running | `exponential_offset_one_peak`, `rayleigh_offset_one_peak` | OffsetsMixturesOnePeak | |
| Theorem 2 (b), Exponential | The best offset is the first failure; there is a best answer exactly where the family without an offset has one there; the peaks; the level stretch before the first entry, lower than at the first failure | the rows and windows of the page | `exponential_offset_first`, `exponential_offset_peaks`, `exponential_offset_level`, `exponential_offset_lower` | OffsetsMixturesNoMemory | |
| Theorem 2 (b), Gompertz | The same, a shape of any sign | exact, running, any late entry | `gompertz_offset_first`, `gompertz_offset_peaks`, `gompertz_offset_level`, `gompertz_offset_lower` | OffsetsMixturesGompertz | |
| Theorem 2a | On an edge or a kink the slopes at two rates bound every member of the family | any concave function; the two families of Theorem 2 (a) | `offset_edge_gap`, `exponential_edge_gap`, `rayleigh_edge_gap` | OffsetsMixturesEdge | (rounding) |
| Theorem 3, first sentence | With the offset held the best `(mu, lam)` is one point and a unit's value there is `P(s)` plus a constant | exact, not all at one age | `inverse_held_best`, `inverse_offset_profile` | OffsetsMixturesInverse | |
| Theorem 3 (a) | More than a third at the first age: no upper limit | the same | `inverse_offset_no_limit` | OffsetsMixturesInverse | |
| Theorem 3 (b) | Less than a third: a highest point exactly where `P(s) >= P(0)` for some `s` in `(0, 1)` | the same | `inverse_offset_best_iff` | OffsetsMixturesInverse | |
| Theorem 4 | `K` is the slope of `P`; the condition of (a) makes it fall to the first failure; (b) one turn at most on a cell with a sign of `K'`, there exactly where `K` changes sign | the same | `inverse_offset_slope`, `inverse_offset_second_slope`, `inverse_offset_falls_at_end`, `inverse_offset_cell`, `inverse_offset_gap` | OffsetsMixturesInverseHand | (that the cells cover the range is computed for the data in hand) |
| Theorem 5 | Weibull, LogNormal, LogLogistic, Gamma: no upper limit, so no best answer | any row that the theorem names | `offset_no_upper_limit`, `offset_no_best_answer` | OffsetsMixturesNoBest | |
| (B) | A limit that is higher inside than on the rest of a compact set gives a local maximum in the end | | `peak_of_limit` | OffsetsMixturesTwoParts | |
| Theorem 6 | For every `K`: exact failures and `K` running units before the first, on which a Weibull, or a LogLogistic, has `K` peaks or more | whole counts, one running unit at each of `K` ages | `running_offset_many_peaks` | OffsetsMixturesPeakCount | |
| Theorem 7 | LogNormal: `K` peaks or more on failures at `K + 2` ages | whole counts | `lognormal_offset_many_peaks` | OffsetsMixturesPeakCount | |
| Theorem 7a | Weibull, LogLogistic: `K` peaks or more on failures alone | whole counts | `weibull_offset_many_peaks`, `loglogistic_offset_many_peaks` | OffsetsMixturesPeakCount | (the two examples in the text are computed) |
| After Theorem 3, `f = 1/3` | `P` has a finite limit at the first failure | exact | `inverse_third_limit` | OffsetsMixturesFinite | the page proves none of the four statements for it |
| Theorem 7b, Weibull, LogNormal, LogLogistic | Finitely many peaks; none where one age explains every row | exact, running from the first failure on, found failed after it | `three_finitely_many_peaks`, `three_smooth` | OffsetsMixturesFiniteThree, OffsetsMixturesAnalytic | |
| Theorem 7b, Gamma and InverseGaussian | Finitely many peaks | exact, not all at one age; for an InverseGaussian other than a third at the first | `gamma_finitely_many_peaks`, `inverse_finitely_many_peaks` | OffsetsMixturesFinite | |
| A LogNormal's peak, (1) | At each offset one best `(mu, sigma)`, which moves continuously | the rows of Theorem 5, not explained by one age | `lognormal_offset_one_best` | OffsetsMixturesLogNormal | |
| A LogNormal's peak, (2) | The slope of the best log-likelihood is `S`, also where the offset passes the age of a running unit; the `n r` sum to 0 there, so `1 / w - 1 / (x1 - gamma)` can be used | the same | `lognormal_profile_slope`, `lognormal_level`, `lognormal_slope_near` | OffsetsMixturesLogNormal | |
| A LogNormal's peak, (3) | Between a rise and a later fall there is a peak in all three parameters | the same | `lognormal_peak_between` | OffsetsMixturesLogNormal | that the fit finds every peak is not claimed |
| Before (B) | At each offset one best `(a, b)`, which moves continuously, and analytically where no running unit is passed; the peaks of the likelihood are those of the profile `P` | any row that Theorem 5 allows; for the analytic part the rows of Theorem 7b | `offset_one_best` (OffsetsMixturesLogNormal), `best_moves`, `peak_of_profile`, `profile_of_peak`; `best_analytic` (OffsetsMixturesAnalytic) | OffsetsMixturesProfile | |
| Theorem 8 | A cell: one best answer near the line, and bounds on the slope and the second derivative of the best value | any function that is concave in its parameters | `cell_theorem`, `slope_on_cell`, `Cell.above_middle` | OffsetsMixturesCell | the numbers `m, k, B1, B2` for given data are computed. Not in Lean, and not computation: that the second slope of a row's log chance is monotone in `z` or a product of two monotone factors, from which its range on a cell is taken |
| The three charts, far | `y` is `log(1 + s d)/s` and `d` at `s = 0`, analytic through it on both sides, for a time of either side of the first failure while `1 + s d > 0`; `y, -y', y''` as means; each monotone in `s` | any row | `far_smooth`, `far_means`, `far_monotone` (OffsetsMixturesCharts), `far_chart` (OffsetsMixturesCover) | OffsetsMixturesCharts | |
| The three charts, near | `y' = -ρ`, `y'' = ρ(1 - ρ)`, at most 1/4; `ρ` is monotone | any row | `near_slopes` | OffsetsMixturesCharts | |
| The three charts, corner | The named terms; `y`, `y'`, `y''` for `e > 0`; `y` convex, highest at an end, at least `min(0, e1 log d)`; the bounds rise with `e` for `1/e >= 4`, `v/w <= 1/1000` | failures, units found failed or running after the first failure | `corner_is` (OffsetsMixturesCover), `corner_slopes`, `corner_range`, `corner_bounds_rise` | OffsetsMixturesCharts | the slopes at the edge `e = 0` itself: `Cell` asks for them from both sides, and in the corner they are there for `e > 0` alone |
| Theorem 9 | The bounds on the hazard of a running unit that the offset passes; its term only rises and is 0 once it is passed | the three laws | `passed_unit`, `passed_unit_rises` | OffsetsMixturesCover | |
| After Theorem 9 | A cell with passed units: left out of the sums, their slopes added to the errors; the best value has its slope at every offset but the passing and is continuous there, so with one sign of the slope it rises or falls all over | any row of Theorem 5, any law | `passed_cell`, `best_slope_off`, `rises_past` | OffsetsMixturesPeaks | that the sign holds on given data is computed |
| Theorem 10 | The corner: the best log-likelihood rises all the way to the first failure | any row that Theorem 5 allows | `corner_rises` | OffsetsMixturesCover | (that `A` bounds the slope on `(0, e1]` is Theorem 8 with its numbers computed; see the row on the corner for the edge `e = 0`) |
| Theorem 11 | The three charts as one range; every peak of the likelihood, in the offset and `(a, b)` together, is on a cell that rises at its start and falls at its end, exactly one on each; and how far a fit can be below the highest. Nothing is asked at a joint but the sign, so a joint can be at the age of a passed unit | any row that Theorem 5 allows; cells of Theorems 8 and 9 | `every_peak_of_the_likelihood`, `corner_end` (OffsetsMixturesPeaks), `every_peak_known`, `below_highest_peak` | OffsetsMixturesCover | (that cells cover the range on given data is computed) |
| A Gamma on exact failures (end of the section on the cover) | At a given offset `log k - ψ(k) = D` and the rate `k / A` are best, and only they; the slope in the offset is `k / A - (k - 1) / H`, above 0 exactly where `J > 0`; a peak has `J = 0` | exact, not all at one age | `gamma_held_best`, `gamma_offset_slope`, `gamma_slope_sign`, `gamma_peak`, `gamma_peak_zero` (OffsetsMixturesGamma), `gamma_slope_J` | OffsetsMixturesGammaEnd | |
| The same, `Λ` | Its slope is between `1/12 - τ²/40` and `1/12`; `ψ'(k) < 1/k + 1/(2k²) + 1/(6k³)`; so the slope of `J` | | `lambda_slope`, `psi_slope_bounds`, `ell_facts`, `log_gamma_is` (OffsetsMixturesDigamma), `gamma_J_slope`, `gamma_cell` | OffsetsMixturesGammaEnd | that the cells cover the range is computed |
| The same, next to the first age | Where `v / A` and `H / A` are at most `f / 4`, and so from there on, `D - l(1/τ)` rises with `-log v` by more than `f / 4`, and there is no peak | the same | `gamma_near_first`, `gamma_no_peak_near_first`, `gamma_near_exists` | OffsetsMixturesGammaEnd | |
| Theorem 12 (a) | No further part gains more than `s`: no mixture is more than `s` better | any row of the four families | `mixture_ceiling`, `rate_mixture_ceiling` | OffsetsMixturesParts, OffsetsMixturesRates | |
| Theorem 12 (b) | The condition at the two ends gives a most likely mixture | the same | `best_mixture_exists`, `rate_best_mixture_exists` | OffsetsMixturesParts, OffsetsMixturesRates | (the bound `s` from a cover is computed) |
| Theorem 13 | For every `K`: `K` failures on which two Exponentials, or Rayleighs, have `K - 1` peaks or more; and Geometrics (the remark) | exact | `exponential_mixture_many_peaks`, `rayleigh_mixture_many_peaks`, `geometric_mixture_many_peaks` | OffsetsMixturesTwoPeaks | |
| Theorem 14 | With an exact failure two parts or more have no upper limit, so no best answer | any row | `mixture_no_upper_limit`, `mixture_no_best` | OffsetsMixturesScale | |
| Theorem 15 | For every `K` of 3 or more: `2 K` failures on which two such laws have `K` peaks or more | exact | `pairs_many_peaks` | OffsetsMixturesPairPeaks | |
| Theorem 16 | One place with a slope of 0 near the fit, a peak, and the fit is below it by at most `g^2 / (2 (1 - K r))` | any function with three continuous derivatives | `peak_beside_fit`; the theorem of Banach that it quotes: `along_two` | OffsetsMixturesBeside, OffsetsMixturesThird | |
| "The number K" after Theorem 16 | The third derivative of a row, how far a part can grow, and the bounds for the three laws | exact, running, found failed | `mix_first`, `mix_third`, `mix_third_le`, `part_grows`, `normal_third`, `logistic_third`, `smallest_derivatives`, `smallest_third` | OffsetsMixturesThirdRow | that the numbers are summed for the data in hand |
| Theorem 17 (a) | LogNormal, Weibull, LogLogistic, Gamma: a highest point where no coefficients explain every failure; an Exponential always | exact, running, any covariates that span | `cured_best_exists`, `cured_exponential_best_exists` (OffsetsMixturesCured), `cured_gamma_best_exists` | OffsetsMixturesCuredGamma | |
| Theorem 17 (b) | Else no upper limit | the same | `cured_no_limit` (OffsetsMixturesCured), `cured_gamma_no_limit` | OffsetsMixturesCuredGamma | |
| Theorem 18 (a), (b) | Every unit failed: the best share is 1. The `n w` of the running units sum to more than the failures: no best point has the share 1 | exact, running | `share_all_failed`, `mixture_share_below_one` (OffsetsMixturesShare), `cured_all_failed`, `cured_share_below_one`, `gamma_share_below_one` | OffsetsMixturesShareLaws | |
| Theorem 18 (c) | The ceiling `U`; where its highest value is at most the failures' weight, a best point with the share 1 | exact, running | `share_ceiling`, `upper_concave`, `mixture_share_one_best` (OffsetsMixturesShare), `lognormal_share_one`, `gamma_share_one`, `exponential_share_one` | OffsetsMixturesShareLaws | (that the condition holds is computed) |

Built on `FirstPage*.lean` (Theorems 1 and 2 of "Proofs That a Fit Has a Solution" for any law of the line), `GeneralBest`,
`GeneralLogConcave`, `GeneralLeindler`, `NormalHazard`.

Of use to other pages: `psi_is`, `hasDerivAt_psi`, `psi_slope_bounds` (the digamma function and its slope as sums, with bounds, for
`k > 0`); `best_analytic` (the best `(a, b)` is analytic in a number that moves the ages); `one_turn`; `finite_zeros`.

## How a proof differs from the page's

- Theorem 2a: the proof gives the bound without the factor `3 / 2` (`offset_edge_ceiling`); the theorem has it as on the page. The step
  "below each of its tangent planes" uses that the slope in `b` is there from both sides, which it is.
- Theorems 6, 7 and 7a: in place of uniform limits the best log-likelihood is followed at finitely many offsets, low, high, low,
  ..., and failures are added one age at a time (`one_more`). Theorem 6 comes from the data of 7a, with one running unit added
  at each of `K` earlier ages while the other counts are large. The counts are whole numbers, which the page has in words.
- Theorem 13: the parts at each peak are told apart by their rates, so "not counting the two parts' names" is part of the statement.
- A Rayleigh's density is 0 at the offset, so its offsets are those before the first failure.
- The InverseGaussian with a ratio: in place of a path at finitely many times one number is enough. By the principle of reflection the
  chance to run at `t` is the integral over `u > 0` of `φ(u + q√t - p/√t) (1 - e^(-2pu/√t))`, and that is log-concave in `(p, q, u)`, as
  `log(1 - e^(-x))` is concave in `log x` and rises. The page could say this and leave the limit out.
- `Λ`: no integral of Binet. The second differences of `k ψ'(k) - 1 - log k + ψ(k)` over whole steps are `-log(1 - 1/j²) - 1/j²`,
  `j = k + 1`, and an inequality between functions of one number does the rest.
- Theorem 7b, Gamma, at `s = 0`: no Stirling series at every order and no Bernoulli numbers. `l(k) - l(k + 1) = 1/k - log(1 + 1/k)`; with
  `D = H(r)`, `r² = 1/k`, the function `H(r) - H(r / √(1 + r²)) - (r² - log(1 + r²))` is analytic, so it is 0 next to 0 or has one sign there,
  and `D - l(k)` is the sum of its values at `k, k + 1, ...`. The page could take this: it is shorter.
- Theorem 7b, the first three: the far chart is used for the whole range, and next to the first failure the limit of the slope does
  what Theorem 10 does on the page.
- Theorem 12 takes ages above 0. The package refuses an exact failure at 0 for an Exponential mixture, so nothing is lost.
- Statement (1) to (3) and the lemmas under them (`OffsetsMixturesProfile`, `OffsetsMixturesStable`) are for any law, and could be
  of use to other pages: the best answer moves continuously with a parameter that is held; the slope of the best value; a peak
  between a rise and a fall.

## What the code uses

`offset_verdict` names Theorems 8 to 11, `_mixture_peak` Theorem 16, `_existence` Theorem 12 and `direct_offset` Theorem 5, the section on a LogNormal's peak and
Theorem 3. No line of the code names Theorem 17 or 18: the fits with a cured share go by their own pages.

## Tried against the package

Log-likelihoods from the definitions here beside `neg_ll` of a fit on random samples, largest relative difference:

| What | Samples | Difference |
| --- | --- | --- |
| Weibull, LogLogistic, LogNormal, Gamma with an offset, every kind of row | up to 200 | 7e-9 (the Gamma's share failed was integrated numerically) |
| Exponential, Rayleigh with an offset, exact and running | 150 each | 4e-16 |
| Exponential with an offset, late entry and windows with an end | 150 | 5e-12 |
| Gompertz with an offset and late entry | 148 | 3e-10 |
| InverseGaussian with an offset; its best `(mu, lam)` at the fit's offset by Theorem 3 | 85 | 3e-16; 4e-6 (the fit's own tolerance) |
| LogNormal and BirnbaumSaunders with a hazard ratio | 60 each | 3e-16 |
| A cured share: LogNormal, Weibull, LogLogistic, Exponential, Gamma (the package's log density and log survival function) | 200 each | 1e-15 |
| Mixtures of two of seven families | 12 each | 5e-16 |

## Found wrong on the page

Nothing so far.
