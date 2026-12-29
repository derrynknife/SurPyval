# truncated.rst: laws of a place and a spread, seen through windows

What `truncated.rst` says of the seven families is in the files `Truncated*.lean`. `TruncatedDefinitions.lean` has the members, the rows with their windows and the log-likelihood; `TruncatedPackage.lean` shows
that these are SurPyval's, in SurPyval's own parameters, for all seven families and with a known hazard ratio (`hr=`). Theorems 6 to 8a are another part's.

`TruncatedTilt.lean` has the Gamma, the Beta and the InverseGaussian by the page's `ψ`, `TruncatedPlanes.lean` the BirnbaumSaunders by the page's `z`; `TruncatedMembers.lean` has Theorems 3 and 4 for any family.

The seven families are the four laws `Family.normal` (Normal; LogNormal on the log of the age), `Family.logistic` (Logistic, LogLogistic), `Family.smallest` (Gumbel, Weibull) and `Family.largest` (GumbelLEV). Rows are failures at a known age, units still
running, found failed by an age, or failed between two, each with a weight above 0 and a window of its own with or without a limit on each side; ties are allowed, and a failure at the very end of its window. "All rows" below means these.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 | A range, or a failure at a known age, has little of its window where the density falls fast before it. | any density | `range_far_out`, `known_far_out` | `TruncatedLemmas.lean` | |
| Lemma 2 | A density that is not much higher at an age than on a stretch is bounded by the chance of the window over the length of the stretch. | any density | `beside_a_stretch` | `TruncatedLemmas.lean` | |
| Lemma 3 | After the mode the density over the chance of the window is at most `K max(a, 1 / (y - l))`. | the four laws | `known_after_mode` | `TruncatedLemmas.lean` | |
| Falling exponentially | `X_+` and its mirror image are concave in the rate `H`, as the variance of `exp(-Hy)` cut to a stretch grows with its length. | all rows | `limits_concave`, `bend_falls` | `TruncatedFallConcave.lean` | |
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
| Theorem 19 | The share of zeros and the law of the other rows come apart, and the best share is the weight of the zeros over that of the units watched from the start; if these all failed at 0 there is no highest point, and if there are none every share is as good. | `zi=True`; no unit only found failed, no window from the start with an upper limit | `zeros_split`, `zeros_best_iff`, `zeros_exists_iff`, `zeros_all_failed`, `zeros_no_matter` | `TruncatedShares.lean` | |
| Theorem 20 | With a free share of zeros, a free share that never fails, or both, there is a highest point if the rows that are left have the four things of Theorem 5. | all rows and zeros; `zi=True`, `lfp=True` or both | `shares_best` | `TruncatedSharesBest.lean` | |
| Theorem 21 | With a known hazard ratio Theorems 3, 4 and 4a hold, there is no highest point with late entry where the failures are not later than the middle of the time watched, and a GumbelLEV has no upper limit where `Γ`, its second sum times the ratio, is not below 0. | as in those theorems | `ratio_no_best_of_one_time` (its two parts are `no_upper_limit` and `near_zero_never_there`, for any steep law, which a law with a hazard ratio is), `ratio_no_best_of_flat`, `ratio_touch`, `ratio_no_best_early`, `ratio_no_upper_limit_at_ends` | `TruncatedOneTime.lean`, `TruncatedTouch.lean`, `TruncatedLateRatio.lean`, `TruncatedEndFailureRises.lean` | |
| Theorem 11 | Where no more than one point has a slope of zero and there is a highest point, a climb arrives there from any start above the highest limit. | as Theorem 1 | `climb_to_best`, `climb_from_anywhere` | `TruncatedClimb.lean` | |
| Theorem 13 (a) | Theorems 1 to 5 and the corollaries hold for the Gamma and the Beta, with their own laws that fall and rise, whatever failures are at the ends of their own windows. | as in those theorems | `gamma_beta_limits`, `gamma_beta_one_time`, `gamma_beta_touch`, `gamma_beta_flat`, `gamma_beta_four_things`, `gamma_beta_known_unwindowed`, `gamma_beta_known_from_start`, `gamma_beta_known_to_end` | `TruncatedOther.lean` | |
| Theorem 13 (b) | With exact failures only, for the Gamma and the Beta, the log-likelihood is strictly concave, a point is a highest one exactly if the slope is 0 there, and there is one at most. If no single time explains every row there is a highest point exactly if every limit is ruled out, or the best one is reached at a law with one parameter 0 and the slope in that parameter is above 0 there. | exact failures in any windows | `gamma_beta_known_concave`, `gamma_beta_known_best_iff` | `TruncatedKnownOther.lean` | |
| Theorem 14 (a) | What the InverseGaussian ends at on every way out, and that there is a highest point exactly if some member is as good as the best of that. | as Theorem 1 | `inverse_limits` | `TruncatedOther.lean` | |
| Theorem 14 (b) | Theorems 3 and 4 hold for the InverseGaussian. | as in those theorems | `inverse_one_time`, `inverse_touch` | `TruncatedOther.lean` | |
| Theorem 14 (c) | With exact failures only the InverseGaussian's log-likelihood is strictly concave; if no single time explains every row, some unit had no upper limit and some was watched from the start, there is one highest point and no other with a slope of 0. | exact failures in any windows; one without an end, one from the start | `inverse_known` | `TruncatedKnownOther.lean` | |
| Theorem 15 (a) | What the BirnbaumSaunders ends at on every way out (`T`, the laws with `v = 0`, those with `u = 0`, and `u = v = 0` in any direction), and that there is a highest point exactly if some member is as good as the best of that. | as Theorem 1 | `saunders_limits` | `TruncatedSaundersLimits.lean` | |
| Theorem 15 (b) | Theorems 3 and 4 hold for the BirnbaumSaunders. | as in those theorems | `saunders_window_one_time`, `saunders_window_touch` | `TruncatedSaundersLimits.lean` | |
| Theorem 16 (a) | What the Gompertz ends at on every way out (`T`, next to no failures, failure at entry or never), and that there is a highest point exactly if some member is as good as the best of that. | every window from the age 0 or later; no time explains every row, or one is touched from both sides and no row is an exact failure | `gompertz_limits` | `TruncatedGompertz.lean` | |
| Theorem 16 (b) | There is a highest point if no time explains or is touched, and some unit without an upper limit failed at a known age, or was running at one after its entry and had failed by another. | as (a) | `gompertz_best_of_open_row` | `TruncatedGompertz.lean` | |
| Theorem 16 (c) | Theorems 3 and 4 hold for the Gompertz. | as in those theorems, windows from the age 0 or later | `gompertz_window_one_time`, `gompertz_window_touch` | `TruncatedGompertz.lean` | |
| Theorem 16 (d) | With exact failures and units still running only, and no window with an upper limit, at most one point has a slope of 0, and there is a highest point exactly if some unit failed and no single time explains every row. | as said | `gompertz_open_windows` | `TruncatedGompKnown.lean` | |
| Theorem 17 (a) | On a triangle of the parameters the log-likelihood is at most the highest, over the corners, of the sum of the rows' planes: Gamma, Beta, InverseGaussian. | all rows, the edges included | `tilt_row_below_plane`, `tilt_below_corner` | `TruncatedPlanes.lean` | |
| Theorem 17 (b) | The same for the BirnbaumSaunders. | all rows, the edges included | `saunders_row_below_plane`, `saunders_below_corner` | `TruncatedPlanes.lean` | |

Not in Lean yet: Theorems 9a, 10, 12 and 18, and Lemmas E1 and E2. The words in brackets after the proof of Theorem 5, that without any one of the four things a limit is finite, are a remark and not in Lean.

## The definitions, beside the package

- The log-likelihood of the seven families, all kinds of rows and windows, `hr` 1, 0.4 and 2.5: 257 random data sets, against `log_likelihood_at`: apart by 2.7e-9 at most.
- `limitTop`, the highest limit: 600 random data sets with ages from a small grid, so with many ties, against `number_to_beat`: the same limits ruled out, and apart by 2.8e-11 at most. (With `H` found by a search in both.)
- `endGain` with and without a hazard ratio: 155 random data sets against `_net_gain`: apart by 4.4e-16 at most.
- The shares, `w0 = f0` and `wi = 1 - lfp_p`: 157 random data sets of the Weibull, the LogNormal and the LogLogistic with `zi`, `lfp` or both, against `log_likelihood_at`: apart by 3.2e-13 at most.
- The four other families, as `TruncatedTilt.lean` and `TruncatedPlanes.lean` have them, against `log_likelihood_at`: Gamma, 37 random data sets, apart by 1.7e-15 at most; Beta, 35, 4.1e-13; InverseGaussian, 30, 1.0e-14; BirnbaumSaunders, 35, 3.3e-15.
- The Gompertz of `TruncatedGomp.lean`: 195 random data sets with shapes from -1 to 1, against `log_likelihood_at`: apart by 3.0e-15 at most. The rule of Theorem 16 (a), with the best limit and the highest member found by a search, on 300 sets with ages from a small grid: in 169 a member is above every limit, and the package fits them; in 91 one time explains every row, and it refuses; in 40 no member is above the best limit, and it refuses 14 and says of the fit of 26 that nothing is highest.
- The rule of Theorem 15 (a), in the same way, on 200 sets: in 114 a member is above every limit, and the package fits; in 68 one time explains every row, and it refuses; in 18 no member is above the best limit, and it refuses 2 and warns of 16.

## On the page

No statement was found false. Two things that Lean asked for:

- Theorem 19: the page did not say what happens where every unit that was watched from the start failed at 0 (no highest point), nor where no unit was watched from the start (the share is in no row). It says both now, and Lean has both.
- Theorem 1 holds for a GumbelLEV with a failure at the end of its own window wherever the steep members are bad ones (`SteepFalls`); this is how Theorem 9 is put together with it.
- Theorem 15: a window that is open on both sides rules the fourth limit out as well, with a row that has two finite ends. The page said "on one side", and says both now.

`TruncatedLimitsRight.lean` (what a row tends to with the mode far off) and `TruncatedRates.lean` (`Tame`: what is asked of a law of a place and a spread) could serve other pages.
