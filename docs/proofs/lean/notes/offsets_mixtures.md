# offsets_mixtures.rst in Lean

Files `OffsetsMixtures*.lean`. "Any row" is an exact failure, a unit still running, one found failed by an age, and an interval,
with weights above 0 and ties.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Theorem 1 (a) | With the offset held the likelihood is that without one on the ages less the offset; a unit last seen running by the offset adds nothing | any row, any window | `offset_held`, `running_before_offset` | OffsetsMixturesHeld | |
| Theorem 1 (b) | With a known hazard ratio above 0 the log-likelihood is concave in the `(a, b)` of the first page | any row, no window | `known_ratio_concave` | OffsetsMixturesHeld | |
| After Theorem 1 | "So the other three statements are those of the family without the option": one best answer exactly where no single time explains every row, no other peak, and a climb converges to it | any row, no window | `known_ratio_one_best_iff`, `known_ratio_only_peak` (OffsetsMixturesHeld); `known_ratio_looked_iff`, `known_ratio_climb`, `known_ratio_climb_looked` | OffsetsMixturesRatio | Theorems 5 and 6 of the first page (the fit in hand) are in `FirstPageCeiling` for any concave function, so they need `known_ratio_concave` alone. `known_ratio_one_best_iff` asks for a failure or a range; running units and units found failed alone are `known_ratio_looked_iff` |
| After Theorem 1, BirnbaumSaunders | With a ratio it is concave in the coordinates in which it is without one | any row | `birnbaum_ratio_concave` | OffsetsMixturesHeld | |
| After Theorem 1, InverseGaussian | With a ratio of 1 or more it is concave on failures and running units | | | | not done: it quotes Prekopa's theorem for a Brownian path |
| Theorem 2 (a) | Exponential, Rayleigh: a highest point exactly where a unit was seen beyond the first failure, else no upper limit; it is the only peak | exact, running | `exponential_offset_one_peak`, `rayleigh_offset_one_peak` | OffsetsMixturesOnePeak | |
| Theorem 2 (b), Exponential | The best offset is the first failure; there is a best answer exactly where the family without an offset has one there; the peaks; the level stretch before the first entry, lower than at the first failure | the rows and windows of the page | `exponential_offset_first`, `exponential_offset_peaks`, `exponential_offset_level`, `exponential_offset_lower` | OffsetsMixturesNoMemory | |
| Theorem 2 (b), Gompertz | The same, a shape of any sign | exact, running, any late entry | `gompertz_offset_first`, `gompertz_offset_peaks`, `gompertz_offset_level`, `gompertz_offset_lower` | OffsetsMixturesGompertz | |
| Theorem 2a | On an edge or a kink the slopes at two rates bound every member of the family | any concave function; the two families of Theorem 2 (a) | `offset_edge_gap`, `exponential_edge_gap`, `rayleigh_edge_gap` | OffsetsMixturesEdge | rounding |
| Theorem 3, first sentence | With the offset held the best `(mu, lam)` is one point and a unit's value there is `P(s)` plus a constant | exact, not all at one age | `inverse_held_best`, `inverse_offset_profile` | OffsetsMixturesInverse | |
| Theorem 3 (a) | More than a third at the first age: no upper limit | the same | `inverse_offset_no_limit` | OffsetsMixturesInverse | |
| Theorem 3 (b) | Less than a third: a highest point exactly where `P(s) >= P(0)` for some `s` in `(0, 1)` | the same | `inverse_offset_best_iff` | OffsetsMixturesInverse | |
| Theorem 4 | `K` is the slope of `P`; the condition of (a) makes it fall to the first failure; (b) one turn at most on a cell with a sign of `K'`, there exactly where `K` changes sign | the same | `inverse_offset_slope`, `inverse_offset_second_slope`, `inverse_offset_falls_at_end`, `inverse_offset_cell`, `inverse_offset_gap` | OffsetsMixturesInverseHand | that the cells cover the range is computed for the data in hand |
| Theorem 5 | Weibull, LogNormal, LogLogistic, Gamma: no upper limit, so no best answer | any row that the theorem names | `offset_no_upper_limit`, `offset_no_best_answer` | OffsetsMixturesNoBest | |
| (B) | A limit that is higher inside than on the rest of a compact set gives a local maximum in the end | | `peak_of_limit` | OffsetsMixturesTwoParts | |
| Theorem 6 | For every `K`: exact failures and `K` running units before the first, on which a Weibull, or a LogLogistic, has `K` peaks or more | whole counts, one running unit at each of `K` ages | `running_offset_many_peaks` | OffsetsMixturesPeakCount | |
| Theorem 7 | LogNormal: `K` peaks or more on failures at `K + 2` ages | whole counts | `lognormal_offset_many_peaks` | OffsetsMixturesPeakCount | |
| Theorem 7a | Weibull, LogLogistic: `K` peaks or more on failures alone | whole counts | `weibull_offset_many_peaks`, `loglogistic_offset_many_peaks` | OffsetsMixturesPeakCount | the two examples in the text are computed |
| Theorem 7b | | | | | not done yet |
| A LogNormal's peak, (1) | At each offset one best `(mu, sigma)`, which moves continuously | the rows of Theorem 5, not explained by one age | `lognormal_offset_one_best` | OffsetsMixturesLogNormal | |
| A LogNormal's peak, (2) | The slope of the best log-likelihood is `S`, also where the offset passes the age of a running unit; the `n r` sum to 0 there, so `1 / w - 1 / (x1 - gamma)` can be used | the same | `lognormal_profile_slope`, `lognormal_level`, `lognormal_slope_near` | OffsetsMixturesLogNormal | |
| A LogNormal's peak, (3) | Between a rise and a later fall there is a peak in all three parameters | the same | `lognormal_peak_between` | OffsetsMixturesLogNormal | that the fit finds every peak is not claimed |
| Before (B) | At each offset one best `(a, b)`, which moves continuously, and the peaks of the likelihood are those of the profile `P` | any row that Theorem 5 allows | `offset_one_best` (OffsetsMixturesLogNormal), `best_moves`, `peak_of_profile`, `profile_of_peak` | OffsetsMixturesProfile | that the best `(a, b)` is smooth in the offset (its slope is in Theorem 8) |
| Theorem 8 | A cell: one best answer near the line, and bounds on the slope and the second derivative of the best value | any function that is concave in its parameters | `cell_theorem`, `slope_on_cell`, `Cell.above_middle` | OffsetsMixturesCell | the numbers `m, k, B1, B2` are computed from the rows |
| The three charts | The far chart is the family after a change of coordinates, smooth through `s = 0`; the corner's named terms | | `far_chart`, `corner_is` | OffsetsMixturesCover | |
| Theorem 9 | The bounds on the hazard of a running unit that the offset passes; its term only rises and is 0 once it is passed | the three laws | `passed_unit`, `passed_unit_rises` | OffsetsMixturesCover | |
| Theorem 10 | The corner: the best log-likelihood rises all the way to the first failure | any row that Theorem 5 allows | `corner_rises` | OffsetsMixturesCover | that `A` bounds the slope is Theorem 8, with its numbers computed |
| Theorem 11 | Every peak is known, one on each cell that rises at its start and falls at its end; and how far a fit can be below the highest | cells of Theorems 8 and 9 | `every_peak_known`, `below_highest_peak` | OffsetsMixturesCover | that cells cover the range on given data is computed |
| A Gamma on exact failures (end of the section on the cover) | The slope of the profile has the sign of `J`; the bounds on the slope of `Lambda`; one zero at most next to the first age | exact | | | not done yet |
| Theorem 12 (a) | No further part gains more than `s`: no mixture is more than `s` better | any row of the four families | `mixture_ceiling`, `rate_mixture_ceiling` | OffsetsMixturesParts, OffsetsMixturesRates | |
| Theorem 12 (b) | The condition at the two ends gives a most likely mixture | the same | `best_mixture_exists`, `rate_best_mixture_exists` | OffsetsMixturesParts, OffsetsMixturesRates | the bound `s` from a cover is computed |
| Theorem 13 | For every `K`: `K` failures on which two Exponentials, or Rayleighs, have `K - 1` peaks or more; and Geometrics (the remark) | exact | `exponential_mixture_many_peaks`, `rayleigh_mixture_many_peaks`, `geometric_mixture_many_peaks` | OffsetsMixturesTwoPeaks | |
| Theorem 14 | With an exact failure two parts or more have no upper limit, so no best answer | any row | `mixture_no_upper_limit`, `mixture_no_best` | OffsetsMixturesScale | |
| Theorem 15 | For every `K` of 3 or more: `2 K` failures on which two such laws have `K` peaks or more | exact | `pairs_many_peaks` | OffsetsMixturesPairPeaks | |
| Theorem 16 | One place with a slope of 0 near the fit, a peak, and the fit is below it by at most `g^2 / (2 (1 - K r))` | any function with three continuous derivatives | `peak_beside_fit`; the theorem of Banach that it quotes: `along_two` | OffsetsMixturesBeside, OffsetsMixturesThird | |
| "The number K" after Theorem 16 | The third derivative of a row, and the bounds for the three laws | exact, running, found failed | | | not done yet |
| Theorem 17 (a) | LogNormal, Weibull, LogLogistic: a highest point where no coefficients explain every failure; an Exponential always | exact, running, any covariates that span | `cured_best_exists`, `cured_exponential_best_exists` | OffsetsMixturesCured | the Gamma, not done yet |
| Theorem 17 (b) | Else no upper limit | the same | `cured_no_limit` | OffsetsMixturesCured | the Gamma, not done yet |
| Theorem 18 | | | | | not done yet |

Built on `FirstPage*.lean` (Theorems 1 and 2 of "Proofs That a Fit Has a Solution" for any law of the line), `GeneralBest`,
`GeneralLogConcave`, `NormalHazard`.

## How a proof differs from the page's

- Theorem 2a: the proof gives the bound without the factor `3 / 2` (`edge_ceiling`); the theorem has it as on the page. The step
  "below each of its tangent planes" uses that the slope in `b` is there from both sides, which it is.
- Theorems 6, 7 and 7a: in place of uniform limits the best log-likelihood is followed at finitely many offsets, low, high, low,
  ..., and failures are added one age at a time (`one_more`). Theorem 6 comes from the data of 7a, with one running unit added
  at each of `K` earlier ages while the other counts are large. The counts are whole numbers, which the page has in words.
- Theorem 13: the parts at each peak are told apart by their rates, so "not counting the two parts' names" is part of the statement.
- A Rayleigh's density is 0 at the offset, so its offsets are those before the first failure.
- Theorem 12 takes ages above 0. The package refuses an exact failure at 0 for an Exponential mixture, so nothing is lost.
- Statement (1) to (3) and the lemmas under them (`OffsetsMixturesProfile`, `OffsetsMixturesStable`) are for any law, and could be
  of use to other pages: the best answer moves continuously with a parameter that is held; the slope of the best value; a peak
  between a rise and a fall.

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
| Mixtures of two of seven families | 12 each | 5e-16 |

## Found wrong on the page

Nothing so far.
