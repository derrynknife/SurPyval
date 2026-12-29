# truncated.rst: laws of a place and a spread, seen through windows

What `truncated.rst` says of the seven families is in the files `Truncated*.lean`. `TruncatedDefinitions.lean` has the members, the rows with their windows and the log-likelihood; `TruncatedPackage.lean` shows
that these are SurPyval's, in SurPyval's own parameters, for all seven families and with a known hazard ratio (`hr=`). Theorems 6 to 8a are another part's.

The seven families are the four laws `Family.normal` (Normal; LogNormal on the log of the age), `Family.logistic` (Logistic, LogLogistic), `Family.smallest` (Gumbel, Weibull) and `Family.largest` (GumbelLEV). Rows are failures at a known age, units still
running, found failed by an age, or failed between two, each with a weight above 0 and a window of its own with or without a limit on each side; ties are allowed, and a failure at the very end of its window. "All rows" below means these.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 | A range, or a failure at a known age, has little of its window where the density falls fast before it. | any density | `range_far_out`, `known_far_out` | `TruncatedLemmas.lean` | |
| Lemma 2 | A density that is not much higher at an age than on a stretch is bounded by the chance of the window over the length of the stretch. | any density | `beside_a_stretch` | `TruncatedLemmas.lean` | |
| Lemma 3 | After the mode the density over the chance of the window is at most `K max(a, 1 / (y - l))`. | the four laws | `known_after_mode` | `TruncatedLemmas.lean` | |
| Theorem 1 | Along members that leave every closed and bounded set the log-likelihood ends no higher than the highest of the four limits, and along some it tends to that. | all rows, `s* > e*`, or `s* = e*` without a failure at a known age; for a GumbelLEV none at the end of its own window | `ways_out` | `TruncatedLimitsReached.lean` | |
| Theorem 2 | There is a highest point exactly if some member is as high as the highest limit, and always if all four are ruled out. | as Theorem 1 | `best_iff_limits`, `best_of_no_limit` | `TruncatedLimitsReached.lean` | |
| Theorem 3 | Where one time explains every row there is no highest point; the log-likelihood has no upper limit with a failure at a known age, and else comes near 0 and never gets there. | all rows | `families_no_best_of_one_time`, `no_upper_limit`, `near_zero_never_there` | `TruncatedOneTime.lean` | |
| Theorem 4 | Where ranges touch at one time from both sides, no member is above `T`, and there is no highest point unless every row fills one of the two sides of one window; then a curve of members is best. | all rows without a failure at a known age | `families_touch`, `touch_best_iff`, `touch_curve` | `TruncatedTouch.lean` | |
| Theorem 4a | Without a window or a row that has two finite ends, and with the units without a window all failed or all running, there is no highest point. | all rows | `no_best_of_flat` | `TruncatedOneTime.lean` | |
| Theorem 5 | Four things together are enough for a highest point. | all rows; for a GumbelLEV no failure at the end of its own window | `families_four_things` | `TruncatedFour.lean` | |
| Corollary 1 | With a failure at a known time and without a window, there is a highest point exactly if no single time explains every row. | all rows | `known_unwindowed_iff`, `between_unwindowed` | `TruncatedFour.lean` | |
| Corollary 2 | The same without upper limits, with a failure at a known time and a unit watched from the start that is more than found failed. | no upper limits | `known_from_start_iff` | `TruncatedFour.lean` | |
| Corollary 3 | The mirror image. | no lower limits | `known_to_end_iff` | `TruncatedFour.lean` | |
| Theorem 9 | For a GumbelLEV with failures at the ends of their own windows before `e*`: with `Γ ≥ 0` the log-likelihood has no upper limit; with `Γ < 0`, or without such a failure, Theorems 1, 2, 5 and 6 hold as they stand. | all rows, `s* > e*` | `no_upper_limit_at_ends`; `ways_out_at_ends`, `best_iff_at_ends`, `four_things_at_ends` | `TruncatedEndFailureRises.lean`, `TruncatedEndFailure.lean` | Theorem 6 for such data: its proof finds members above the limit and then uses Theorem 2, which is here |
| Theorem 19 | The share of zeros and the law of the other rows come apart, and the best share is the weight of the zeros over that of the units watched from the start. | `zi=True`; no unit only found failed, no window from the start with an upper limit | `zeros_split`, `zeros_best_iff`, `zeros_exists_iff` | `TruncatedShares.lean` | |
| Theorem 20 | With a free share of zeros, a free share that never fails, or both, there is a highest point if the rows that are left have the four things of Theorem 5. | all rows and zeros; `zi=True`, `lfp=True` or both | `shares_best` | `TruncatedSharesBest.lean` | |
| Theorem 21 | With a known hazard ratio Theorems 3, 4 and 4a hold, there is no highest point with late entry where the failures are not later than the middle of the time watched, and a GumbelLEV has no upper limit where `Γ`, its second sum times the ratio, is not below 0. | as in those theorems | `ratio_no_best_of_one_time`, `ratio_no_best_of_flat`, `ratio_touch`, `ratio_no_best_early`, `ratio_no_upper_limit_at_ends` | `TruncatedOneTime.lean`, `TruncatedTouch.lean`, `TruncatedLateRatio.lean`, `TruncatedEndFailureRises.lean` | |

Not in Lean yet: Theorems 9a, 10, 11, 12, 13, 14, 15, 16, 17 and 18, and Lemmas E1 and E2.

## The definitions, beside the package

- The log-likelihood of the seven families, all kinds of rows and windows, `hr` 1, 0.4 and 2.5: 257 random data sets, against `log_likelihood_at`: apart by 2.7e-9 at most.
- `limitTop`, the highest limit: 600 random data sets with ages from a small grid, so with many ties, against `number_to_beat`: the same limits ruled out, and apart by 2.8e-11 at most. (With `H` found by a search in both.)
- `endGain` with and without a hazard ratio: 155 random data sets against `_net_gain`: apart by 4.4e-16 at most.
- The shares, `w0 = f0` and `wi = 1 - lfp_p`: 157 random data sets of the Weibull, the LogNormal and the LogLogistic with `zi`, `lfp` or both, against `log_likelihood_at`: apart by 3.2e-13 at most.

## On the page

Nothing was found wrong so far. Two things that Lean asked for:

- Theorem 19: with zeros and no other unit that was watched from the start, the best share would be 1, which no member has. `zeros_best_iff` and `zeros_exists_iff` therefore name some unit above 0 that was watched from the start. The page says so only through "the best `f0` is the weight
  of the zeros over that of the units watched from the start".
- Theorem 1 holds for a GumbelLEV with a failure at the end of its own window wherever the steep members are bad ones (`SteepFalls`); this is how Theorem 9 is put together with it.

`TruncatedLimitsRight.lean` (what a row tends to with the mode far off) and `TruncatedRates.lean` (`Tame`: what is asked of a law of a place and a spread) could serve other pages.
