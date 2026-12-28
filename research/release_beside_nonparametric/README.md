# 0.36 and 0.37 on the same data: the non-parametric side

`nonparametric.py` fits random samples with two versions, asks each model for all that it can say, and lists what differs.

    PYTHONPATH=<tree of v0.36> python nonparametric.py run old.jsonl --seeds 0:10
    PYTHONPATH=<tree to compare> python nonparametric.py run new.jsonl --seeds 0:10
    python nonparametric.py compare old.jsonl new.jsonl

146 cases, ten samples each, 2 to 90 units, ages in units of 1, 0.001 and 10,000, with ties or none: `KaplanMeier`, `NelsonAalen` and `FlemingHarrington` (counts, late entry, weights); `Turnbull` with its three estimators (ranges, units found failed, running units, windows on either side); `CompetingRisks` with both estimators of the survival (counts, weights, late entry, ranges); `CoxPH` with the four ways to take ties (counts, weights, late entry, strata, robust and clustered variances, residuals) and `fit_tvc`; probability plots by nine plotting positions; the log-rank tests, Gray's test and `FineGray`. About ten minutes a version on one core.

The two defaults that 0.37 changes on purpose are named in each call (`heuristic=`, `how=`). Bootstrap bounds are seeded.

## The rehearsal: v0.36 beside 717b2d7c1's successor 74b7f640b

1460 fits, 22,960 answers the same to 1e-7 (plots 1e-5) with the same warnings. No fit is slower by three times and five seconds. `CoxPH` without weights, the three curves without weights, the tests and the incidences on exact ages gave no difference but the ones below.

Told of in the changelog, counted by its entry: weights and the bounds at late ages (824), rows that say nothing (391), bounds of weighted Cox curves (124), a weighted Kaplan-Meier's 0 (84), `CompetingRisks.df` (79), units withdrawn early (65), a unit still running in a window (29), a curve at 0 before a later entry (16), offsets of plots (10), the name of the default plotting positions in a refusal (8), `on_d_is_0` with one age (1). Looked at beside: in the 152 weighted sets of bounds that changed, none changed before the first failure of a unit with more than half of the weight at risk, as the entry says.

Not told of, or not in full:

| what | answers | verdict | why |
|---|---|---|---|
| `Turnbull`, and plots by it: a row that says nothing *beside the others* is left out. That is also a unit found failed (`c=-1`) at or after the last age at which the others can have failed. `x=[[10, 11], [11, 11]]`, `c=[2, -1]`: survival past 11 was 0.223 and is 0.368 with the default estimator. | 1194, and 13 by the bootstrap | right now | The entry of #2447 names units running at 0 or before the first failure and ranges as wide as their window, not units found failed late. The rule is the same: such a row has chance 1 whatever the curve. The default estimator counted it as a failure all the same. `silent_rows.py`: on 199 samples the curve is that of 0.36 on the other rows, to 1e-8, and so are the bounds, to 1e-15, on the 43 where no other change can touch them. |
| `CompetingRisks` with ranges: `Hf` where the survival is 0 | 6 | right now | It is infinite; it was 36.7368, which is -log(1e-16), or `nan` with a numpy warning. |
| `Turnbull` in windows: three warnings in other words | 26 | right now | They say "No finite maximum", or that no verified maximum was reached. The curves are the same. |
| `Turnbull`, Kaplan-Meier estimator, windows on the right: `d` at two ages is 0 and was 1.5e-7 and 1.5e-10 | 1 | right now | What a search that had not ended left there; the curve is the same to 1e-7. |

The rule for the first line lets every difference of such a sample pass, so run `silent_rows.py` with the last comparison too.
