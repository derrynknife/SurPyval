# truncated.rst: which truncated data a Weibull can be fitted to

Read: READY at 28b49353f

Families: Weibull

This note has the rows for the Weibull of Theorems 1 to 6, with 4a, the corollaries and the lemmas before them. The data are any mix of failures at known ages, units still running, units found
failed and units that failed between two ages, with any weights above 0, each with a window of its own that may have a start, an end, both or neither. The other laws of the page (LogNormal, Normal,
Logistic, LogLogistic, Gumbel, GumbelLEV) are not in these files, and are left out of every row of the table. Theorem 7 for the Weibull is in `LateEntry.lean` (`best_iff_late`, `best_iff_from_start`).

The answer in one theorem is `truncated_weibull` (`TruncatedWeibull.lean`): comparisons of the ages say that there is a best answer, or that there is none, or else there is one exactly if some Weibull
reaches a number that is worked out from the rows.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1, Lemma 2, Lemma 3 | Bounds on the chance of a range, and on a density, over the chance of the window. | Any rows | - | | They only serve the page's proof of Theorem 1. The Lean proof goes by the ways that the parameters can run off (`EveryLimit.lean`) and does not use them. |
| "One time explains every row" | An age explains every row exactly if the latest start of what is known is not after the earliest end. | Any rows | `oneAge_iff_ages` | `TruncatedLaws.lean` | |
| "The limits" | The highest log-likelihood of the four laws that a Weibull tends to, from the rows alone: `numberToBeat`. The two curves of power laws are concave in the power. | Any rows | `numberToBeat` (a definition); `power_laws_concave` | `TruncatedLaws.lean`, `TruncatedCurves.lean` | |
| Theorem 1 | Weibulls that leave every closed and bounded set of scales and shapes end no higher than the number to beat, and some end just there. | Any rows, some row saying something | `ends_at_most_number`, `ends_at_number` | `TruncatedBest.lean` | |
| Theorem 2 | There is a best answer exactly if some Weibull reaches the number to beat. If there is no such number (minus infinity) there is one. | Any rows | `best_iff_reaches_number`; `number_bot_iff` with `best_of_four` | `TruncatedLimits.lean`, `TruncatedBest.lean` | |
| Theorem 2 | A Weibull that reaches the number proves that there is a best answer, at least as high; one below it is not the best. | Any rows | `best_of_reaches`, `below_is_not_best` | `TruncatedBest.lean` | |
| Theorem 3 | If one age explains every row there is no best answer, given a failure at a known age or some room about the age: with such a failure the log-likelihood has no upper limit; without one it comes as near to 0 as one likes and is below 0 for every Weibull. | Any rows, some row saying something | `none_at_one_age`, `no_limit_at_one_age`, `near_zero_at_one_age` | `TruncatedBest.lean` | |
| Theorem 4 | If the ranges only touch at one age, in windows that nest, no Weibull is above the number of the two shares. There is no best answer, but where every row fills one of the two sides of the age in one window: then the best answers are the Weibulls with the right shares, one at least at each shape that is large enough. | Rows without a failure at a known age | `touch_bound`, `none_if_touch`, `level_if_filled` | `TruncatedTouch.lean` | |
| Theorem 4a | If no window has both a start and an end, no unit was alive at one age and had failed by another (the age at which a unit entered counts as one at which it was alive), and the units without a window all had failed or all were running, there is no best answer. | Any rows, some row saying something | `none_if_spread_out` | `TruncatedBest.lean` | |
| Theorem 5 | Four things that can be read off the rows are enough for a best answer. They hold exactly if the number to beat is minus infinity, so each is needed for that. | Any rows | `best_of_four`, `number_bot_iff` | `TruncatedBest.lean` | |
| Corollary 1 | If some unit without a window failed at a known age, there is a best answer exactly if no one age explains every row. ("If" holds as well where it is known to have failed between two ages.) | As it says | `best_iff_one_free_failure`, `best_of_one_free_range` | `TruncatedBest.lean` | |
| Corollary 2 | The same if no window has an end, some failure has a known age, and some unit watched from the start is more than found failed. | As it says | `best_iff_late_any` | `TruncatedBest.lean` | |
| Corollary 3 | The same if every unit was watched from the start, some failure has a known age, and some unit whose window has no end had failed by some age. | As it says | `best_iff_right_any` | `TruncatedBest.lean` | |
| Theorem 6 (a) | The best limit is the law that falls like a power of the age, and for the units that entered late the squared logs of the ages are less, in the mean, than under that law seen through the same windows (the page's `D₊ > 0`): there is a best answer. The mirror image for the law that rises, with the age to that power for its square; a unit whose window has no end counts there with minus what it lived through. | Any rows | `best_beside_fall`, `best_beside_rise` | `TruncatedBeside.lean` | |
| Theorem 6 (b) | The best limit is the flat law and the number `D₀` is above 0, at the share of failed units among those without a window (any share if there are none): there is a best answer. | Any rows | `best_beside_flat` | `TruncatedBeside.lean` | |
| Theorem 6 (c) | Every window has a start and an end, the best limit is the flat law, and the squared logs of the ages are less, in the mean, than under it: there is a best answer. | As it says | `best_beside_flat_closed` | `TruncatedBeside.lean` | |
| Theorems 2 to 5 together | Four things give a best answer; three kinds of rows have none; for all others there is one exactly if some Weibull reaches the number to beat, which is then finite. | Any rows, some row saying something | `truncated_weibull` | `TruncatedWeibull.lean` | |

## How the statements read

- Ages, not their logs: a start of `0` is the page's `-∞`. The density is per unit of the age, on the page per unit of its log. A failure at the age `x` then adds `log x` less, the same for every
  Weibull and every limit (the package adds it as `density`).
- The page leaves out rows whose range is their whole window. Lean allows them; they add 0. Where every row is such a row all Weibulls are equally good, and `best_iff_reaches_number` holds still.
- Theorems 1 and 2 on the page ask that no one age explains every row, or that the ranges touch and no failure has a known age. Lean has no such condition: `numberToBeat` is `⊤` where one age explains
  every row and a failure has a known age, and at least 0 where there is room about that age, as `limits_of` of the package has it.
- In Theorem 4 the page asks for one window that lies between the two groups. `WindowsNest` compares the windows two by two; the two are the same (`common_window`), and it is what `_only_touch` tests.
- In Theorem 6 (b) the share of failed units among those without a window is `1 - exp (-lam)`. As on the page it says nothing where these are all failed or all running.
- `fallSquare` and `flatMean` are written out; `fallSquare_is_mean` and `flatMean_is_mean` show that they are the means of the page, as integrals. `middles` is the sum for the law that rises
  (`RareFailures.lean`).
- What the package reads: `settled` is `FourThings` (true) and the condition of `none_at_one_age` (false); `spread_out_fits` is the condition of `none_if_spread_out`; `number_to_beat` is `numberToBeat`;
  `Limit.beaten_by` is `best_of_reaches` (it asks for more, a margin of 1e-9). With `w=` the package scales the weights to a mean of 1, so its number is Lean's divided by the mean weight, on both sides
  of the comparison. With no row that says anything the package's number is minus infinity and Lean's is 0; the package refuses such data first. Rounding is not in Lean: neither that margin, nor ages that the package takes for the same.
- For the rows that are left, "there is no best answer" needs that *no* Weibull reaches the number, which one fit below it does not show. The package does claim it for some data:
  the fit warns that there is no finite maximum after a search finds no Weibull above the number, and `maximum_check()` and `has_maximum` call it proven by Theorem 12 (b) of the page, a search over boxes.
  Neither is in Lean.

## Tried against the package

- `numberToBeat`, worked out in Python from the formulas of `TruncatedLaws.lean`, against `number_to_beat`, and "it is minus infinity" against `settled` being true: random rows of all kinds with random
  windows, 4,000 draws of one to five rows. No difference (relative 1e-6 for the best power law, which is a search on both sides).
- `FourThings`, the conditions of Theorems 3, 4 and 4a and of the whole curve against `settled`, `_only_touch`, `spread_out_fits` and the comparison in `_why_level`: 4,480 random data sets, on few ages so that
  many touch (116, 3,597, 115, 1,295 and 180 of them meet the conditions). No difference.
- On a quarter of those with no best answer and no failure at a known age, the log-likelihood on a grid of 15,000 Weibulls: none above the number to beat.

## Found wrong on the page

Nothing in the theorems. The remark in the proof of Theorem 5, that each of the four things is needed for a number to beat of minus infinity, needed a word on the fourth: without it the ranges either touch,
and then the limit there has a finite value, or an age explains every row with room about it, and then the page gives no value and Theorem 3 says that there is no best answer. Lean gives 0 there, so "exactly" holds.

## Of use to other pages

`FirstStep` (`TruncatedBeside.lean`: a function near 0 as its limit, a first term and a small rest; sums, logs and "above its limit"); `ahead_quotient` (the chance between two ends that shrink together, to any order);
`end_share`, `start_share` (`TruncatedTouch.lean`: the share of one side of an age only rises as the window shrinks); `share_along` (some scale gives any share, at each shape that is large enough); `concave_ratio`,
`concave_density` (`TruncatedCurves.lean`); `explained_grows`, `outside` (`TruncatedBest.lean`).
