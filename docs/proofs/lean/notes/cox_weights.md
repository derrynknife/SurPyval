# cox_weights.rst in Lean

Files that begin with `CoxWeights`. Theorems 1, 2, 4 and 5 are about given data: any units with covariates and weights above 0, and any event times,
each made of *shares* (`Share`): with Breslow's ties an event time is one share; with Efron's as many as it has failures, each with the part `1 / m` of them and
`S_k = S_0 - (k / m) D_0`. `breslowShare` and `efronShare` (`CoxWeightsTies.lean`) are these for the rows of `CoxRows.lean`: late entry, any ties; a
count of `n` is `n` rows. The rows are those of ONE stratum: `Lam`, `q`, `a` and `curve` add up all shares given, so that with two
strata they would not be the curve of one (the page speaks of no strata; `weights_row_at_risk` has it as a hypothesis). Theorem 3 is about chance: units whose failures have the intensities `Y_i e^(β' Z_i) λ` given the past (`Cohort`), by the
`Failures` of `AalenWeightsCounting.lean`.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| "The setting" | The shares give the page's `S_0`, `dΛ` and `dM̂` for Breslow's ties. | Any rows of one stratum | `breslow_words` | `Ties` | |
| "The setting", the score | `U(β)` is the slope of the log partial likelihood of `cox.rst`, for Breslow's ties and for Efron's. | Any rows of one stratum | `breslow_score`, `efron_score` | `Ties` | |
| The variance, its two forms | `e^(2 β' z) ∑ {a + q' D}²` is `e^(2 β' z) {A + 2 q' C + q' Σ q}`, by clusters too. | Any | `weights_two_forms` | `Curve` | |
| Theorem 1 | With the log of one weight moved by a little there is exactly one root of the score; the derivative of that root is `D_i`, and that of the curve is `e^(β' z) {a_i(t) + q(t)' D_i}`, at every `t` and `z`. | Any, where the information has an inverse at the fit | `weights_influence`, `breslow_influence` | `Influence`, `Ties` | |
| Theorem 1, Efron's ties | The same with Efron's `U_i` and `I`; and the page's formulas for the growth of `Λ` and for `a_i`. | The same | `efron_influence_curve`, `efron_S`, `efron_growth`, `efron_influence` | `Ties` | |
| Theorem 2 | With all weights times one number the root, the curve and its variance stay; the first part of the variance that it replaces is divided by the number, so that it is another one. | The same | `weights_scale`, `weights_scale_replaced`, `weights_scale_changes` | `Curve` | |
| Theorem 3, the variance | With `β` known the difference of `Λ(t)` and `∫ 1(S_0 > 0) λ ds` has the mean 0 and the variance `E ∑ ∫ (w_i / S_0)² dN_i`. | Failures with these intensities, no two at one time; `w_i / S_0` bounded | `weights_mean_variance` | `Mean` | |
| Theorem 3, the covariance | With the score, up to `t` or to any later time, it is `E ∫_0^t ∑ Y_i w_i² e^(β' Z_i) (Z_i - E) λ / S_0 ds`; and 0 if all weights are the same. | The same, and `w_i (Z_i - E)` bounded | `weights_mean_covariance`, `weights_mean_one_weight` | `Mean` | |
| Theorem 4 (a) | What a sole failure with the share `h` adds to each `a_i`; with `h = 1` nothing to any. | An event time with one failure | `weights_last_influence` | `Curve` | |
| Theorem 4 (b) | `Z_j - E = (1 - h) (Z_j - E_-)`; what it adds to the scores, together at most `2 r w_j (1 - h)` in size with `r` the range of the covariate at risk. | The same | `weights_last_scores`, `weights_last_small` | `Curve` | |
| "The last ages" | The part of the units with `h > 1/2` has the mean of its squares for its variance, and its covariance with the other part is 0. | As Theorem 3 | `weights_set_aside` | `Mean` | That the page's variance with these set aside is right with estimated coefficients: the page does not claim it |
| Theorem 5 | While a unit is at risk `a_i(t) = K - e_i Γ_x(t)`, and constant when it is not; a cluster's is a line `K - R Γ_x` between entries and leavings; so `A` and `C` come from the five sums, piece by piece. | Any | `weights_line`, `weights_left`, `weights_cluster_line`, `weights_one_pass`, `weights_row_at_risk` | `Curve` | How long it takes |
| After Theorem 5 | For a unit at risk `K` and `-e_i Γ_x` are both at most 0. | Any | `weights_no_cancel` | `Curve` | The binary tree; rounding |

Theorem 1 is by Mathlib's inverse function theorem. That there is *one* root for each weight is shown and not supposed: where the information has an inverse
the score falls strictly along every line, for every choice of the weights (`root_unique`).

Not in Lean: the simulations, and what the page says it does not prove.

## Definitions to compare

- `S0`, `E`, `dL`, `dM`, `U`, `score`, `info`, `Lam`, `curve`, `q`, `dfbeta` (`D_i`), `a`, `variance` (by clusters `cl`; each unit its own with `cl = id`): the page's, in
  `CoxWeightsSetting.lean`. `tilt w i ep`: the weights with that of `i` times `e^ep`.
- `replaced`: the variance that the page's replaces. `gam`: `Γ`, both ends with it. `aBefore`: `K`. `Steady`: no row of the cluster enters, leaves or fails.
- `Cohort`, `gain` (`w_i / S_0`), `pull` (`w_i (Z_i - E)`), `target`, `Cohort.score`, `heavy`, `light`.

## Tried against the package

By lines written from these definitions: 80 random samples of 12 to 39 units, one or two covariates, log-normal weights, late entry, censoring, ties, Breslow's and
Efron's. At the 924 event times before any failure is set aside the curve agrees with `Hf` to `1e-15`, the standard error taken out of `cb` to `1.2e-15`, and with all
weights times 7.3 it is the same to `1.2e-15`; the score at the fit is 0 to `5e-15`; and the derivative in the log of a weight, by two more fits, agrees to `2e-7`
of the curve. By clusters, 60 random samples by `fit_tvc` (one to three rows a unit), 671 event times: the curve to `7e-16` and the standard error to `9e-16`.

## Wrong on the page

Nothing found.
