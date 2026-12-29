# rows.rst

Every theorem and lemma of `docs/proofs/rows.rst` is here but for Theorem 2 (d), and its table of other measures. The Lean files say
what a row is worth once the program's steps are those written in them; that the program takes these steps was read and tried, and is
not proven (below).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 | Only the order of the ages counts for what is taken and which terms it has | any row, any form | `rows_order_only` | RowsTerms | nothing |
| Theorem 1, which rows are taken | A row is taken exactly if its flag goes with its ages, it is legal, and it is not running at its own entry age | any row, any form | `row_taken_iff` | RowsTerms | missing values (NaN), which are no ages |
| Theorem 1, the terms | The terms add the log of the chance of what is known, given its window | any row taken, any law on the ages with `∞` | `row_value` | RowsTerms | nothing |
| Lemma 2 | Many rows are taken row by row, and refused if one is | any rows | `rows_taken`; the rows put together: `rows_same_units` | RowsChanges | the steps of the grouping itself |
| Theorem 2 (a) | Another order, rows put together or taken apart: the same likelihood | any rows, counts and weights | `rows_same_units`, `rows_any_order`, `rows_put_together`, `rows_taken_apart` | RowsChanges | nothing |
| Theorem 2 (b) | A life cut into stays | failed at a known age or running | `rows_stays` | RowsChanges | nothing |
| Theorem 2 (c) | Joined data | any rows | `rows_joined`, `rows_joined_weights` | RowsChanges | nothing |
| Theorem 2 (d) | Digits saved | - | none | - | all of it: it is about a file |
| Theorem 2 (e) | Another clock | any rows; the density above 0 at the failures | `rows_clock`, `divide_clock`, `rows_rescaled`, `rows_rescaled_regions` | RowsChanges | that a named family is closed under a change of units is asked for |
| Theorem 3 (a) | `to_xrd` gives the units at risk from after the entry up to and with the last age | failed at a known age or running, entered late or not | `risk_to_xrd`, `risk_step` | RowsAtRisk | nothing |
| Theorem 3 (b) | `from_xrd` refuses exactly if more came than were running, and else gives `d` and `q - e` | the same | `risk_refused_iff`, `risk_given_back` | RowsAtRisk | nothing |
| Theorem 3 (c) | The counts come back exactly if all entered before the first age, the rows if none entered late | the same | `risk_counts_back_iff`, `risk_rows_back_iff` | RowsAtRisk | nothing |
| Theorem 3 (d) | The rows given have the same numbers at risk and failed | the same | `risk_same_table`, `risk_ages_gone` | RowsAtRisk | the estimates are not named: they are functions of these numbers |
| Theorem 4 | A row says nothing exactly if what is known and the window are the same above `x₀` | any legal row but a failure at a known age | `silent_iff`; its term is 0: `silent_adds_zero`, `silent_row_adds_zero`; the remark and the table: `silent_no_window`, `silent_table`, `silent_not_normal` | RowsSilent | nothing |
| Theorem 5 | A result never changes with such rows exactly if it is that of the others | any rows, any result | `silent_result_iff` | RowsSilent | nothing |
| Theorem 5 (a) | The likelihood | any rows and weights | `silent_likelihood`, `silent_likelihood_weights` | RowsSilent | the computer's derivative of a term that is 0 |
| Theorem 5 (b) | The numbers at risk | running at `x₀` or before, every failure above | `silent_risk` | RowsSilent | the estimates are not named, as above |
| Theorem 5 (c) | Turnbull's masses at rest; Kaplan-Meier's, Nelson-Aalen's and Fleming-Harrington's numbers made of them | any rows and windows with a chance | `turnbull_silent_share`, `turnbull_silent_rest`, `turnbull_silent_counts`, `turnbull_silent_km_na`, `turnbull_silent_fh`, `turnbull_silent_fh_km`, `turnbull_silent_fh_var` | RowsSilentTurnbull | the piece cut in two by a new age; that the steps come to rest |
| Theorem 5 (d) | `i = (N + 1) G`, and the positions are free of `N` exactly for `A = 0`, `B = 1` | any units at risk | `silent_rank`, `silent_positions_iff` | RowsSilent | nothing |
| Theorem 5 (e) | The mean log spacing is another multiple of itself | units running at 0 | `silent_spacings` | RowsSilent | nothing |
| Theorem 5 (f) to (i) | What the program does with such rows | - | none | - | all of it: no theorem, but what was read |
| Theorem 6 | In a regression each row has its own covariates | any rows, any law for each covariate | `rows_regression` | RowsChanges | nothing |

## How the statements read

- An age is a number or infinite (`EReal`). A law is any probability on the ages with none at `-∞` (`Life`); what is at `∞` never fails.
- The density of Theorem 1 is any function, as the theorem says only at which age it is taken.
- Theorem 2 (e) asks for a density above 0 at the ages of the failures: `log(q f)` is `log q + log f` only there. The page's laws have
  it, or the likelihood is no number.
- Theorem 4 has "for every law" in "says nothing", so "only if" asks for a family with at least one law. One is enough.
- Theorem 5 says "never changes" as: one such row put in at any place, or taken away, changes nothing.
- In Theorem 5 (c) `fh_h` takes a count within 1e-9 of a whole number as that number. `fh` does not.

## Tried against the package

- `take` of RowsTerms, written out in Python, against `SurpyvalData`: 37,584 rows typed in the three forms, with every flag, window and
  infinite age. 1,740 are taken. In none do the verdict or the terms differ.
- `to_xrd` and `from_xrd` against RowsAtRisk: 6,000 random data sets, most of them entered late, 1,550 refused. None differs, in the
  table, the refusal or the counts given back. In 493 running units were lost without a word, as the page says.
- `fh` and `fhVar` against `fh_h` and `fh_var_h`: 20,000 pairs of counts, whole and in part; the largest relative difference is 1e-14.
- The numbers that the page quotes under Theorem 5 (c) are those of 0.36.

## Found wrong on the page

No theorem. But the text about the package under Theorem 5 is older than the package. Since "Rows that say nothing change neither a
Turnbull estimate nor AICc and BIC" and "Plotting positions do not count units that say nothing either", such rows are left out there:

- (c): `S(8)` is 0.277 with 300 units running at 0 as well, not 0.201, and the bounds with 40 of them are 0.052 and 0.753, not 0.258 and
  0.538. The formulas hold for a computation that uses the rows, which `Turnbull` was.
- (g): a range as wide as its window is no longer counted as a failure in AICc and BIC.
- (d): `plotting_positions` still moves, but the fit by `how="MPP"` and its plot rank the others alone.
- The list "The result is another one" at the end names `turnbull`, `ic_sample_size` and `_pivotal._units` still.

## Of use to other pages

`Known.ages`, `SaysNothing` and `silent_iff` (`RowsSilent.lean`), for any page that leaves rows out; `fh_between`, Fleming-Harrington's
hazard between two areas under `1 / u` (`RowsSilentTurnbull.lean`); `Terms.value` (`RowsTerms.lean`), the likelihood of a row of any kind.
