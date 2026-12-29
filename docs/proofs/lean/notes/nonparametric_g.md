# nonparametric.rst, Theorems 22 to 26 and 29 to 31

Read: READY at d5c3d84d5

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| Theorem 22 | The best answers are a bounded set, not empty, exactly when no direction puts every unit that had counted an event level with or ahead of all inspected then or later; with one, no best answer is alone; and there is none if a unit without an event is behind all that had one. | Any units, each with its own inspections, counts and covariates; both likelihoods (`how`). | `slopes_bounded_iff`, `slopes_ray_of_ahead`, `slopes_none_of_behind` | `NonparametricSlopesExist.lean` | |
| Theorem 23 | Between two answers the likelihood is at least the weighted geometric mean of theirs; every peak is a best answer; the log of the highest likelihood at given coefficients is concave in them. | The same. | `slopes_log_concave`, `slopes_better_near`, `slopes_peak_best`, `slopes_highest_concave` | `NonparametricSlopesPeaks.lean` | |
| Theorem 24 | The slope from a mean function that is `ε` short differs from a true slope by at most `√(2 ε Q) + 2/3 ε V`. | The same. | `slopes_slope_error` | `NonparametricSlopesError.lean` | |
| Theorem 25 | From slopes at the fit and around it, each with an error: a best answer exists, none is much above the fit, and the best coefficients are near. | The same. | `slopes_fit_in_hand` | `NonparametricSlopesInHand.lean` | |
| Theorem 26 (i) | With late entry a best answer is the only one exactly when the arrows lead from every end to every other. | Any censored rows whose windows run to the last piece, with any weights above 0. | `late_only_iff` | `NonparametricLateOnly.lean` | |
| Theorem 26 (ii) | Two kinds of pieces have a slope below 0 at every best answer. | Any supports in any windows. | `late_slope_neg_of_window`, `late_slope_neg_of_better` | `NonparametricLateOnly.lean` | |
| Theorem 26 (iii) | The same supports and windows have one best answer with one count and many with another. | The page's three kinds of rows. | `late_counts_decide_one`, `late_counts_decide_many` | `NonparametricLateOnly.lean` | |
| Theorem 29 | The ceiling of a box. | Any rows, in all the pieces or in one of finitely many windows. | `boxes_ceiling`, `boxes_tops_zero`, `boxes_tops_ceiling` | `NonparametricBoxes.lean` | |
| Theorem 30 | Near the fit nothing is higher than it by more than the greatest slope. | The same. | `boxes_near_fit` | `NonparametricBoxes.lean` | |
| Theorem 31 | (i) no masses are above the greatest ceiling; (ii) there is a best answer; (iii) the least a row's ratio can be. | The same. | `boxes_all`, `boxes_best`, `boxes_ratio` | `NonparametricBoxes.lean` | |

Theorem 32 is not here.

## How a statement here differs from the page's words

- 22 to 25: a mean function is any function that is 0 at 0 and never falls. "Bounded" is said of the coefficients and of the mean function at the inspections. The likelihoods are products of Poisson chances, so the constants
  that the page leaves out are in them. That no column is a mix of the others and a constant is not asked for: such a direction is one of Theorem 22's.
- 23: "concave in the log of the mean function" is said without the log, as a geometric mean, so that a mean function that is 0 somewhere is in it. An answer under which the counts cannot happen (the page's `-∞`) is shown to be
  no peak by itself, along the plain mix of two mean functions.
  A peak (`SlopePeak`) is an answer that is no worse than any whose coefficients, and whose mean function at every inspection, are within some `ε > 0` of it.
- 24: `V` is any number that is at least 0 and at least each `|⟪z, v⟫|`. One slope serves all directions. Its form is the page's `g*`.
- 25: `H` is any number that is at least each `ρ ⟪g - g_j, c_j⟫ + 2 ρ η`; any finite number of directions will do. An answer with the likelihood 0 is left out of the ceiling, as its log in Lean is 0 and not `-∞`.
- 26: that each piece lies in some support is not needed. The pieces are counted from 0.
- 29: `z_j = 0` where `l_j = 0` is not needed. 30: that `C` is convex is not needed. In both the masses are those under which each row can have been seen; the others have the log-likelihood `-∞`, and the claims are plain for them.
- 31 (i), (ii) speak of the likelihood and not of its log, so that these masses are in it too.

## Tried against the package

- `slopeLik`: 78 fits of `PanelCountRegression` (both `how`, 8 units, two covariates, counts with ties) are the highest of all answers tried in this likelihood, 60 beside each fit and those of a search over the steps and the
  coefficients from it.
- The rows, windows and slopes of 26 and 29 to 31 are those of `Windows.lean` (`massOf`, `pieceLik`, `PieceBest`), with the slopes written as on the page. They were not tried anew.

## Found on the page

Nothing false. Hypotheses that are not needed: see above.
