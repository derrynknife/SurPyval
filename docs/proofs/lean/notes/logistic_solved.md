# logistic_solved.rst: the regressions, in SurPyval's own parameters

Read: READY at f46b84cea

The page's theorems for the Logistic, the LogLogistic and the regression with `mu + k'z` (or `log alpha + k'z`) for the middle of a unit are in `LogisticSolved.lean`, `LogisticAges.lean`, `LogisticNewton.lean`, `LogisticLook.lean` and `LogisticVerified.lean` (see `README.md`). This note is of what
`LogisticSolvedOdds.lean` adds: the same for `LogisticPO` and `PO(LogLogistic)`, in the parameters that SurPyval has.

Data, in every row: units failed at a known age, still running, failed by an age or failed between two, in any number, with weights above 0 and any finite number of covariates; no late entry and no right truncation. For `PO(LogLogistic)` and `AFT(LogLogistic)` the ages are above 0.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 | Minus the log-likelihood is, but for a number, a sum of convex functions of one number each; the bound on how the second slopes change, as what it comes to over a whole step. | all four kinds | `lineLogLik_eq`, `row_log`; `lookBend_slow`, `End.bend_slow` | `LogisticSolved.lean`, `LogisticConvex.lean` (for the odds it is the same sum, by the rows "The unknowns" below) | The bounds of the third slopes themselves |
| Lemma 2 | At `θ + h` the second slope is, in every direction, at least `exp (-M \|h\|)` times what it is at `θ`, as long as `b` is above 0 there. | all four kinds | `Looks.bend_slow`; for the odds it is of the same sum | `LogisticLook.lean` | |
| The unknowns, `LogisticPO` | The likelihood is that of the Logistic with the spread `sigma` and the middles `mu + sigma g'z`, and the best answers are the same. | all four kinds | `logisticPO_lik_eq`, `logisticPO_best_iff` | `LogisticSolvedOdds.lean` | |
| The unknowns, `PO(LogLogistic)` | The likelihood is that of `LogisticPO` at `log alpha`, `1 / beta` and `g` on the logs of the ages, less what does not hang on the parameters, and the best answers are the same. | all four kinds | `loglogisticPO_lik_eq`, `loglogisticPO_best_iff` | `LogisticSolvedOdds.lean` | |
| The unknowns, `AFT(LogLogistic)` | The likelihood is that of the regression of `LogisticAges.lean` at `log alpha` and `-g`, and the best answers are the same. | all four kinds | `loglogisticAFT_lik_eq`, `loglogisticAFT_best_iff` | `LogisticSolvedOdds.lean` | |
| Theorem 1 | There is one best answer at most. | all four kinds, and the rows determine the unknowns | `logisticPO_one_best`, `loglogisticPO_one_best` | `LogisticSolvedOdds.lean` | Convexity is not said again: it is of the numbers of the line, `lineLogLik_concave` and `lineLogLik_strictConcave` |
| Theorem 2 (a) | There is a best answer exactly if no direction with `b` not falling agrees with every row. | a failure at a known age or between two | `logisticPO_exists_iff`, `loglogisticPO_exists_iff` | `LogisticSolvedOdds.lean` | |
| Theorem 2 (b) | There is one exactly if no direction at all agrees and the highest place of all has `b > 0`. | units running or failed by an age only | `logisticPO_exists_iff_looked`, `loglogisticPO_exists_iff_looked` | `LogisticSolvedOdds.lean` | |
| Theorem 3 | Newton's steps go to the best answer from any start with `b > 0`. | all four kinds | `logisticPO_newton`, `loglogisticPO_newton` | `LogisticSolvedOdds.lean` | The last sentence: that whole steps are taken from some step on, and how fast the distances then fall |
| Theorem 4 | One look says that there is one best answer, how far below its the likelihood is, and how far off it is. | all four kinds | `logisticPO_verified`, `loglogisticPO_verified` | `LogisticSolvedOdds.lean` | |

*The definitions.* `oddsSurv` and `oddsHaz` are the two formulas of `ProportionalOddsFitter`. `oddsSurv_odds` says that the odds are `phi` times the baseline's, and `oddsHaz_dens` that the hazard times the chance to live longer is the slope of the chance to have failed. The baselines are `logisF` and `logisDens` of
`LogisticSolved.lean` and `llSurv` and `llDens` of `LogisticEntry.lean`.

*Tried against the package.* `logisticPoLik`, `loglogisticPoLik` and `loglogisticAftLik`, worked out with 60 digits, beside minus `neg_ll` of `LogisticPO`, `PO(LogLogistic)` and `AFT(LogLogistic)`: 200 random samples of 12 rows of the four kinds, with weights and one to three covariates, at random parameters. The largest difference
is `6e-16` of the likelihood.

*Found wrong on the page.* Nothing.
