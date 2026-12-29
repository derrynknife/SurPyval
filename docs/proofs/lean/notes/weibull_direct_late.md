# weibull_direct_late.rst

Read: READY at bb7bb4105

A Weibull from failures at known ages and units still running, each under watch from an age of its own, and what goes with it.

*Data A*: rows with `Row.Legal` and `Row.Followed` (a failure at a known age, or a unit still running; the window begins at any age, 0 for "from the start", and has no end; weights above 0), at least one failure. Units of no use, still running at the age at which they entered, may be among them.
`SomeFromStart` is the page's `n_0 > 0`, `AllLate` its `n_0 = 0`. `al` and `M` are any numbers with the finite log ages between them (`Within`), `R = M - al`.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Theorem 1 (a), (b) | A shape is the best one, with some scale, exactly if it is above 0 and the mean log age under watch, weighted by `exp (b t)`, is the mean log age of the failures. With its best scale the log-likelihood is `-r log I(b)` and a number, and there is one peak at most. | A | `late_shape_iff`; `eq_ridge`, `le_ridge`; `one_top_followed`, `top_is_best_followed`; the slope of `F` is `hasDeriv_tiltMean` | `LateLook`, `LateEntry`, `TiltedMean` | |
| Theorem 1 (c) | When there is a best one. | A | `best_iff_from_start`, `best_iff_late` | `LateEntry` | |
| Lemma 1 | The curvature of `F` is at most `R + 3/b` times its slope, `R` times if all units entered late. | A | `third_tail`, `third_bounded` | `TiltedMean` | |
| Theorem 2 | One look says how far off the best shape is, and that there is one. | A, `q ≤ 1/2` | `late_look_start`, `late_look_late`; the round numbers `1.39 q / k` and `0.24 q b`: `SlowBend.look'`, `late_look_share` | `LateLook`, `OneLook`, `LateLastShape` | |
| Theorem 3 | Newton's steps from `q ≤ 1/4` go to the best shape, and `q` falls to 0.73 of its square. | A | `late_steps_start`, `late_steps_late`, `SlowBend.steps` | `LateLook`, `OneLook` | The bounds of `q_3`, `q_4`, `q_5` are a little wider in Lean: 1.9e-6, 2.7e-12, 5.4e-24. |
| Lemma 2 | Two ends for the search. | A | `late_upper_end`, `late_lower_end_page`, `late_lower_end_late` | `LateEnds` | |
| Theorem 4 | The search with two ends and Newton's places has `q ≤ 1/4` after at most `2 h + 2` looks, `h` from the first two ends; from there Theorem 3 holds. | A, a best shape between the ends | `late_search_start`, `late_search_late` with `J = 0` and Newton's places as the proposals | `LateSearch` | |
| Theorem 5 | The same with any places proposed, after at most `2 h + 2 + J` looks. | The same | `late_search_start`, `late_search_late`; the count is `hunt_width` | `LateSearch` | |
| "Good proposals", all late | Halley's step for `F` from `q ≤ 1/4` leaves at most `1.72 q ^ 2`. | A, all late; any `F` with a constant `k` | `halley_step` | `LateLastSteps` | |
| "Good proposals", from the start | Halley's step in the log of the shape from `q ≤ 1/4`, where the size of `b F` is at most 1/2, leaves at most `0.94 q`, and at most `0.6 q` from `q ≤ 1/8`. | A, some from the start | `halley_log_step`, `halley_log_step_near` | `LateLastSteps`, `LateHalleyNumbers` | |
| "Good proposals", the last steps | From `q ≤ 1/4` places that are Newton's or Halley's, in any order, go to the best shape; `q ≤ 0.94 ^ n / 4` after `n` of them, `q ≤ 0.6 ^ n / 8` after `12 + n`; each says how far off it is. | A | `late_last_steps_start`, `late_last_steps_late` | `LateLastShape` | |
| The gap of a fit (in the code, not on the page) | No Weibull has a log-likelihood that is more than `r abs(F b) (-log (1 - q)) / k` above that of the shape `b` with its best scale. | A, `q ≤ 1/2` | `late_lost_start`, `late_lost_late` | `LateLastShape` | Without late entry the code takes a smaller number, `stop_bound` in `OneWayWeibull`. |
| Theorem 6 | For a rate `μ k(t) exp (θ g(t))` the best `θ` is the one root of the same equation; when there is one, on which side of 0, how far from 0 at least; one look and Newton's steps hold with `k = R`. | Any measure as the time under watch, with its density `n k`; `g` between `α` and `M`, no closer bounds being possible, and not constant; `r > 0` events | `tilted_best_iff`, `bounded_root_iff`, `bounded_root_place`, `slowBend_bounded` with `SlowBend.look`, `SlowBend.steps` | `TiltedMean`, `OneLook` | |
| After Theorem 6: the Gompertz | The best shape is where the mean age under watch, weighted by `exp (ν x)`, is the mean age of the failures; there is one unless all failures are at the greatest age; it rises exactly if the plain mean is below. | Data A, on the age itself | `gompertz_best_iff`, `gompertz_best_exists_iff`, `gompertz_rising_iff` | `GompertzRows` | |
| The same: one peak, not only one best answer; what is lost; none if only a rising hazard is allowed and the mean age under watch is not before the failures' | | Data A, on the age itself | `gompertz_top_is_best`, `gompertz_lost`, `gompertz_none_rising` | `LateGompertz` | |
| The same: how it is found | Two ends to begin with, on either side of 0; doubling; the search; Newton's and Halley's last steps. | Data A, on the age itself | `gompertz_first_rising`, `gompertz_first_falling`, `gompertz_doubling`, `gompertz_search`, `gompertz_last_steps` | `LateGompertz`, `LateMeasureSteps` | |
| After Theorem 6: the processes and the covariate | When there is a best one: Cox and Lewis's, Goel and Okumoto's, Yamada's, the Rayleigh process, an Exponential with one covariate. | One system from 0 to `T`; for any time under watch `any_exists`, `rising_exists`, `falling_exists` | `cox_lewis`, `goel_okumoto`, `yamada`, `rayleigh` with `rayleigh_time`, `one_covariate` | `LateProcesses` | For the covariate the likelihood is taken as in the text, `r log μ + θ (sum of z) - μ (sum of w exp (θ z))`. |
| A Gumbel and a GumbelLEV | The same as a Weibull on the logs: the best answer by its equation, one peak at most, when there is one, what one look says is lost, two ends, the search, the last steps. | Failures at known ages and units still running, each watched from an age of its own or from the start; for a GumbelLEV failures and units found failed, in windows with an end or none. A failure at the end of its window (the start of it for a Gumbel) is allowed | `gumbel_is_score`, `lev_is_gumbel`, `lev_best_iff`, `lev_top_iff`; `gumbel_best_iff`, `gumbel_top_is_best`, `gumbel_exists_start`, `gumbel_exists_late`, `gumbel_look_start`, `gumbel_look_late`; `upper_end`, `lower_end_page`, `root_within_pos`; `search_tail`, `search_within`, `steps_tail`, `steps_within` | `LateGumbel`, `LateUnits`, `LateUnitsEnds`, `LateMeasure`, `LateMeasureSteps`, `LateMeasureExists` | Other rows (ranges, two-sided windows) are not the solved case. |
| Theorem 7 | Zeros split off: the best law is that of the data without them, the best share `z / (z + n_s)`. | `z > 0` zeros and rows of data A above 0, one of them watched from 0; any law, not only a Weibull | `zeros_split`, `zeros_best_iff` | `LateZeros` | |
| Theorem 8 (a) | With all running units at `T` the likelihood splits, and the best share is `(r / N) / F(T)` or 1. | Failures up to `T`, running units at `T`, all from the start; any law with `F(T) > 0` | `share_split`, `share_best_iff` | `LateShare` | |
| Theorem 8 (b) | The best law of the failures alone, if it has `F(T) ≥ r / N`, is a best answer. | The same, any set of laws | `share_from_failures` | `LateShare` | |
| Theorem 8 (c) | If a law expects more failures than there were, the share 1 is not the best with it. | The same | `share_below_one` | `LateShare` | |
| Theorem 8 (d) | For seven families the plain fit is the best answer exactly if it expects no more. | | | | Not in Lean: it rests on Theorem 5 of `limited_share.rst`. |
| Theorem 9 (a) | At a peak with the share 1 the Weibull is the plain fit. It is a peak if its `F(T)` is below `r / N`, and none if above. | The data of Theorem 8, a Weibull | `share_one_is_plain`, `plain_is_top`, `plain_is_no_top`, `plain_likelihood`; its `F(T)`: `plain_chance` | `LateShareWeibull` | |
| Theorem 9 (b) | With `r / N ≥ 1 - e^-3 = 0.9502` there is one peak in all: the plain fit with the share 1 if that expects no more than `r / N` to have failed by `T` (also if just that), else one with a share below 1. | The data of Theorem 8 with failures at two different ages, a Weibull | `one_share_peak`; that there is a plain fit: `plain_exists`; that a peak with a share below 1 is one of the failures alone: `below_one` | `LateShareNearlyAll`, on `CountingPeaksRightEnd` | |

*By computation only*, on the page too: the number of looks on made-up samples; the example with two peaks; that there are never two peaks with a share below 1.

## Tried against the package

`research/lean/tries/late.py`, 300 random samples, with late entry for none, some and all units. `lateF`, `tiltVar` and `tiltThird`, worked out from their words by quadrature, are the numbers of one look of the package to 3e-14; `halleyLog` and `halleyPlace` are its two steps to 2e-13;
at the shape of the fit `lateF` is 0 to 5e-14; and `ziChance` and `likelihood` are the package's likelihood with `zi=True` and `lfp=True` to 5e-16.

`research/lean/tries/late_line.py`, 600 samples each for a Gumbel and a GumbelLEV: `gumbelLik` and `levLik` are the package's likelihood to 4e-15, and the package has an answer exactly where `gumbel_exists_start` and `gumbel_exists_late` say so.

## Found

- **Halley's step in the log of the shape had no proof with units watched from the start, and needs a condition**: near `b F = -0.86` its divisor is 0. The package now takes it, once `q ≤ 1/4`, only where the size of `b F` is at most 1/2. No fit moved by more than its last digit.
- **Theorem 9 (a) was false in one case.** It said that the plain fit is a peak also where its `F(T)` is equal to `r / N`. There it depends on the data, and the page now has an example where it is none.
