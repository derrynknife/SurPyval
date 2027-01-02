# The rows: notes

The page is `docs/proofs/rows.rst`, the tests
`surpyval/tests/test_rows_mean_what_the_proofs_say.py`.

## From the page to the code

| Page | Code | What could differ |
| --- | --- | --- |
| the table of rows | `test_rows...said`, `legal`, `terms_of` | written from the page, not from the code |
| Lemma 1, each step | `data_formats.exact_or_range`, `_xcnt_x`, `_check_interval_flags`, `_xcnt_censoring`, `format_truncation`, `xcnt_handler`, `_one_sided_rows`, `_check_truncation_bounds`; `SurpyvalData._split_to_observation_types` | a step that does arithmetic on an age; which end of a window is open |
| Lemma 2 | `group_xcnt`, `group_sort_weighted`, `xcnt_order`, `unique_pairs` | rows equal in all of x, c, t, w, and in no less |
| Theorem 1, the sum | `ParametricFitter._log_likelihood` | the sign of the windows |
| Theorem 2 (c) | `likelihood_weights` | the scale is that of all rows together |
| Theorem 2 (e) | `data_ops.rescale_time` | it divides |
| Theorem 3 | `_entered_before`, `_handled_xcnt_to_xrd`, `xrd_to_xcnt` | entered strictly before |
| Theorem 5 (c) | `turnbull._em`, `_emicm`, `fleming_harrington.fh_h` | which step is repeated |
| Theorem 5 (d) | `plotting_positions`, `rank_adjust` | N, and the units at risk |
| Theorem 6 | `add_covariates`, `regression_neg_ll` | the windows are per row |

## Found on the way, not changed

1. A single infinite age in a one-column `x` is taken, with any flag; as the pair
   `[inf, inf]` it is refused. Kaplan-Meier's reading of a unit running at infinity is on
   purpose.
2. `rescale_time` does not look at the rows again. Two ages next to each other in the
   computer's numbers can become one: the range from 1.6755237842136572 to the next
   number, divided by 1.3101834896028761, is empty, and its log-likelihood is -inf.
3. `from_xrd` cannot tell that late entries are lost where no more came than left running.

4. `Turnbull.fit(..., turnbull_algorithm="EM")` without windows moves with units running at
   0 for Nelson-Aalen's estimate too: S(7) from 0.497 to 0.475 with 300 of them.

## Every function that compares a censoring code itself

Found by reading the syntax trees for a comparison of a name `c` with a code: about 360
functions outside the tests. The page names those that make the terms, the numbers at
risk or the verdict of a fit. The rest are starts, plots, summaries and messages.

## The second reading

Turnbull's bounds shrink with units running at 0, for every estimator: the variance is
worked out from numbers at risk that have the silent units spread over the failures' ages.
Where some row reaches below 0, a unit running at 0 is not silent for Turnbull's estimate.
