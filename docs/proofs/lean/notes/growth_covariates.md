# growth_covariates.rst

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| Theorem 1 | If the limiting process has a best fit, the model has one exactly if the log-likelihood rises in `s` there; any two best fits have the same `s` and the same rate all over what was watched. | failures at known times, late entry, covariates that change | `growth_covariates_best_iff`, `growth_covariates_one_best` | `GrowthCovariatesModel` | |
| The remark after Theorem 1 | Where a combination of the covariates separates the events from time watched without one there is no best fit, for any baseline and for counts; the limiting process has a best fit exactly if none does. | any stretches | `growth_separated_none`, `growth_limit_best_iff`, `growth_poisson_best_iff` | `GrowthCovariatesSeparated` | |
| Theorem 2 | Items watched alike: no best fit without covariates, none with them. | known times and counts, any baseline | `growth_alike_none` | `GrowthCovariatesAlike` | |
| The remark after Theorem 2 | For the models with one shape the two conditions of Theorem 3 of growth.rst decide it, and they are what the code refuses by. | known times and counts | `growth_alike_refused`, `growth_alike_best_iff` | `GrowthCovariatesCounted` | |
| Theorem 3 | A condition on the failures' times that is enough for a `MusaOkumoto` to have no best fit. | failures at known times, items watched alike | `growth_musa_none` | `GrowthCovariatesAlike` | |
| The remark after Theorem 3 | One time for each failure is all that has to be looked at. | - | `growth_musa_ages` | `GrowthCovariatesAlike` | |

**The definitions.** `GrowthData` has the stretches of time from `a` to `b`, each with its covariates, and the number of events at its end; `covLik` is the log-likelihood in `α`, `s` and `β`, which are one-to-one with the parameters of the package. `AlikeData` has items watched over one stretch, and for each event its time or the
interval in which it was counted. `alikeOf` makes one of a `History` of growth.rst, with the items the events are of. A best fit is a highest point among the `s > 0`. The logs of the factorials of the counts, in which no parameter is, are left out.

**More than the page.** `growth_alike_best_iff` says both ways: if the limiting process has a best fit with the covariates, the model has one exactly under the two conditions. That is what the code calls "best" for items watched alike; the page has the words for "none" only. It holds for `CrowAMSAA`, `Duane` and `CoxLewis` as well. The
numbers of events need not be whole.

**Tried against the package.** On 36 random fits to failures at known times (`GoelOkumoto`, `YamadaDelayedS`, `RayleighDefects`) `covLik` was the package's log-likelihood to 6e-16, and on 180 fits to counts (`MusaOkumoto` too) `alikeLik` was to 2e-14. On the 180 samples with counts of the three models with a line, the package refused
exactly the 59 that `growth_alike_refused` is about. On 4000 random samples the condition of Theorem 3 at the times of `growth_musa_ages`, at 3000 times along the stretch, and by `_no_less_late` said the same.

**Not theorems.** The allowance for rounding, within which nothing is decided, and that Newton's method finds the best limiting process.

**Found wrong on the page.** One sentence is too wide. After Theorem 2: "For the three models of Theorem 1 `P` is strictly concave, for counts too ... there is none where the events' mean of `u` ... is not above the mean of `u` that the limiting process gives over `W`." It needs that not every event was counted over the whole of `W`: if
every one was, `P` is the same at every shape, and every shape is as good as every other (Theorem 3 of growth.rst, the last sentence). `growth_alike_refused` has it as `hn`. The code is right: such data are a tie to it.
