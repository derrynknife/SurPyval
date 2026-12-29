# regressions_by_moments_two_laws.rst in Lean

Read: READY at d98e61718

Files that begin with `TwoLaws`. The data of Theorems 1 to 3 are those of `regressions_by_moments.md`: rows with weights, ages above 0,
covariates, condition (R). Those of Theorems 4 and 5 are a random sample, `RandomSample`: units that are independent and alike, each
with covariates `Z` that are bounded and whose variance matrix `C` has an inverse, and a `T` above 0 that is independent of
them; the age is `e^(γ Z) T`. An *answer* there is whatever solves what it is to solve for the first `N` units, for every `N` from some on.
The estimates of Theorem 5 are supposed to be measurable functions of the sample (and the shape too, for the likelihood of a
LogLogistic), which the page does not name: without it "goes in law" has no meaning.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| "From the logs" | Least squares on the logs has exactly one answer. | Any | `two_laws_one_least` | `Least` | |
| "By moments", the LogNormal | If the covariates do not explain every age, exactly one LogNormal regression is most likely: that with the coefficients of least squares on the logs and with the mean of the squares for `σ²`. | Any | `two_laws_lognormal_moments_likely`, `two_laws_lognormal_moments_one` | `NormalFit` | |
| The same, in brackets | The spread `√(log(1 + V))` from the mean and the variance of the ages is below `√(log N)`. | Weights of 1 or more, `N ≥ 2` in all | `two_laws_lognormal_spread_bound` | `NormalFit` | |
| Theorem 1 | If the covariates do not explain every age, exactly one LogLogistic regression has the coefficients of the means, the mean `e^θ0` at `z = 0` and the relative variance `V` (and then at every `z` the mean `e^(θ0 + γ z)` and the same `V`): `tan w / w = 1 + V`, `beta = π / w`, `alpha = e^θ0 sin w / w`. | Any | `two_laws_one_regression`, `two_laws_moments_iff`, `two_laws_one_moments`, `two_laws_moments_scale` | `Shape` | |
| Theorem 1, the steps | Four steps bring `w²` within `1.7e-18` of itself. | Any | `two_laws_four_steps` | `Shape` | |
| Theorem 2 | `V < N - 1` and `beta > 2 + 8 / (π² N)`. | Weights of 1 or more, `N ≥ 2` in all | `two_laws_variance_bound`, `two_laws_shape_bound` | `Shape` | |
| Theorem 3 | For a LogNormal and a LogLogistic, the coefficients from the means or from the logs: exactly one best law by spacings if the covariates do not explain every age, and Newton's steps reach it from any start. | Weights of 1 or more | `two_laws_spacings_one` | `Spacings` | |
| Theorem 3, if they do | All brought ages are the same, and there is no best law. | The same, two units or more | `two_laws_spacings_none` | `Spacings` | |
| Theorem 3, other units | With all ages times `k` the coefficients and the spread stay and the scale is times `k`; with the covariates `B z + h` the law at each unit is the same. Coefficients from the means stay from the means, and from the logs from the logs. | The same | `two_laws_spacings_time`, `two_laws_spacings_covariates` | `Spacings` | |
| Theorem 4 (a) | If `T` has the mean `e^θ0`, then with probability 1 there is exactly one answer from the means from some `N` on, and it goes to `(θ0, γ)`. | A random sample | `two_laws_means_arrive` | `Means` | |
| Theorem 4 (b) | If `T` is LogLogistic with a shape above 1 and at most 2, then with probability 1 `V` grows without limit and the shape by moments goes to 2. | A random sample | `two_laws_shape_to_two` | `Infinite` | |
| Theorem 5, the table | `√N` times the error of `γ` goes in law to a normal one with the mean 0 and the variance matrix `κ C⁻¹`, `κ` as in the table, for each of its six cells. | A random sample; from the means a LogLogistic has a shape above 2 | `two_laws_lognormal_means`, `two_laws_lognormal_logs`, `two_laws_lognormal_likely`, `two_laws_loglogistic_means`, `two_laws_loglogistic_logs`, `two_laws_loglogistic_likely` | `Table` | (For any law of `T` with the variance that is needed: `two_laws_means_normal` (`MeansNormal`), `two_laws_logs_normal` (`LogsNormal`)) |
| Theorem 5, last sentence | The `κ` of the logs is below that of the means at every `σ` and at every shape above 2. | | `two_laws_logs_below_lognormal`, `two_laws_logs_below_loglogistic` | `Kappa` | |

The page quotes a classical theorem for maximum likelihood: that its error is normal with one over the information. Nothing is
quoted here. For the LogNormal the most likely coefficients are shown to be those of least squares
(`two_laws_lognormal_likely_least`). For the LogLogistic the limit is proven for this family (`two_laws_likely_loglogistic`, file
`LikelyLaw`, from `Score`, `MostLikely`, `LikelyNear` and `LikelyNormal`), for whatever most likely regressions are taken. That
there is one from some `N` on is not said there: the page does not claim it in this theorem.

Of others: the four steps are Theorem 3 of `direct_moments_and_spacings.rst` (`loglogistic_moment_steps`), Newton's steps its Theorem 5
(`rows_hill`, `halved_newton_arrives`). The strong law of large numbers, the central limit theorem and Slutsky's are Mathlib's.

Not in Lean: what the page says between its theorems. That is the table of the precision kept (the numbers of Theorem 5 put into each other), what
it says of a Weibull at the end of Theorem 5, and what was computed (small samples).

## Definitions to compare

- `logLogisDens`: the density of a LogLogistic. `HasMoments`: its mean and its variance by integrals over that density, with a
  finite mean square. `IsLogLogistic`: `T` has that density. A LogNormal: `log T` has the law `gaussianReal mu v`, `v = σ²`.
- `sampleMeasure`: the log of the product of spacings for any distribution function and density, ties by the density. `BestMember`:
  no member of the family has a higher one, by the place `mu` and the spread `sigma` of the log age (`LogLogistic.ff`,
  `LogNormal.ff` of `DirectSpacingsFit.lean`).
- `SolvesFirst`, `LeastFirst`, `MostLikely`: the first `N` units solve (1), have the least squares, are most likely.
- `ErrorNormal`: convergence in law (Mathlib's `TendstoInDistribution`) to `multivariateGaussian 0 (κ • C⁻¹)`; `C` is `spreadOf`.

## Tried against the package

100 random samples of 8 to 39 rows with 1 to 3 covariates and counts of 1 to 3 (ages from either law). `AFT(LogLogistic)` by moments solves (1) and
`tan w / w = 1 + V` as defined here to `2e-15`, both bounds of Theorem 2 held, its `sf` is the one here to `3e-16`, and its mean by integrating
`logLogisDens` is `alpha w / sin w` to `8e-12`. `LogNormalAFT` by moments has the coefficients of least squares to `2e-14`; by maximum
likelihood, which is a search, to `4e-6`. By spacings both laws have the coefficients from the logs, and none of 8,000 places near a fit has a higher
`sampleMeasure`.

## Wrong on the page

Nothing found.
