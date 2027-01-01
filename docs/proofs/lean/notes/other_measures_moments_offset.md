# other_measures.rst: a fit by moments with an offset, without windows

Read: READY at bd67fc5d7562bf6c6f2a5cb96d7ea91595e9f40d

Families: Weibull, Exponential, Rayleigh, Gamma, LogNormal

Theorem 5, both paragraphs. The page has the LogLogistic too, and that is not here. All of it is about exact numbers: nothing here covers rounding, or shows that the package's search for the shape finds it.
The fit in windows is in `moments_offset_windows.md`.

- **The data** (`CountedAges`) are failures at known ages with a count above 0 for each, no windows, and ages can be any numbers. `D.mean`, `D.var` and `D.skew` are the mean, the variance and the skewness of
  the ages as `moments_proof.py` works them out: the means of the squares and of the cubes of the distances to the mean are over all units, without a correction. `D.NotOne` says that the ages are not all the
  same, and `D.first` is the first failure.
- **The laws** have a density. `offsetLaw γ α β` is that of a Weibull at `x - γ` after the offset and 0 before it (`MeasureOffsetMomentsLaw.lean`), `exponentialAt γ lam` and `rayleighAt γ σ` have theirs
  written out, `gammaAt γ a b` is Mathlib's Gamma with the shape `a` and the rate `b`, moved by `γ`, and `logNormalAt γ μ σ` the law of `γ + exp z` for Mathlib's Normal `z`.
- **The equations.** `meanOf`, `varOf` and `skewOf` are integrals over the law: of `x`, and of the square and the cube of the distance to the mean, the last over the cube of the standard deviation.
  `HasNumbers μ m v g` says that they are `m`, `v` and `g`, and `D.SameThree μ` that they are those of the ages. `same_by_powers`: that says the same as equal means of `x`, `x ^ 2` and `x ^ 3`.
- **The number `g_0`** is `logSkew`, the skewness of the log of a unit Exponential. The distribution function of that log is `1 - exp (-exp x)`, a Gumbel of smallest values (`log_is_gumbel`).
- **The offset of a Weibull** is `startAt m v β = m - √v / √(V / M ^ 2)`, with `M` and `V` the mean and the variance of the Weibull with the offset 0, the scale 1 and the shape `β`. The page says "a formula of
  `m`, `v` and `g`": `g` gives the shape (`one_shape_of_skew`), by no closed formula.
- **The proof** is not by the page's Lemma B, which is not in Lean in its general form. For the Weibull its case `k(x) = x ^ p` is `skew_power_lt` of `MeasureOffsetMomentsCurves.lean`. The Gamma and the
  LogNormal are solved by a formula.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Theorem 5 | For the Weibull the equations of the mean, the variance and the skewness have exactly one solution with an offset if the skewness is above `g_0`, and none otherwise. | Failures at known ages, not all the same; and any mean, variance above 0 and skewness | `weibull_of_ages`, `weibull_three_moments`; the equations by the powers of the ages `same_by_powers`; if the ages are all the same there is none `none_of_one_age`; examples `moments_met`, `starts_too_late`, `skewed_too_low` | `MeasureMomentsOffset.lean`, `MeasureMomentsOffsetExamples.lean` | |
| Theorem 5 | `g_0` is the skewness of a Gumbel of smallest values, `-12 √6 ζ(3) / π ^ 3`, which is -1.1395 to four places. | | `log_is_gumbel`, `logSkew_number`, `logSkew_near` | `MeasureMomentsOffset.lean`, `MeasureMomentsOffsetGumbel.lean` | |
| Theorem 5 | The skewness strictly rises as the shape falls, from `g_0` and without an upper limit, and each value above `g_0` is that of one shape. | | `skew_by_shape`, `skew_ends`, `one_shape_of_skew` | `MeasureMomentsOffset.lean` | |
| Theorem 5 | For the Gamma and the LogNormal the same with `g_0 = 0`. | Failures at known ages, not all the same; and any mean, variance above 0 and skewness | `gamma_of_ages`, `gamma_three_moments`, `gamma_numbers`, `logNormal_of_ages`, `logNormal_three_moments`, `logNormal_numbers`, `one_cubic_root` | `MeasureMomentsOffsetOthers.lean` | |
| Theorem 5 | For the Exponential and the Rayleigh the equations of the mean and the variance always have exactly one solution, and it starts at `m - √v` and at `m - √(v π / (4 - π))`. | Failures at known ages, not all the same; and any mean and variance above 0 | `exponential_two_moments`, `rayleigh_two_moments` | `MeasureMomentsOffset.lean` | |
| Theorem 5 | The second paragraph: a member with these moments that starts before the first failure exists just if there is a solution and its offset, by its formula, is below the first age. | Failures at known ages, not all the same | `weibull_before_first`, `exponential_before_first`, `rayleigh_before_first`, and the last part of `gamma_of_ages` and of `logNormal_of_ages`; examples with such a member `moments_met`, `exponential_met`, `rayleigh_met`, and without one `starts_too_late`, `two_four_four`, `one_and_three` | `MeasureMomentsOffset.lean`, `MeasureMomentsOffsetOthers.lean`, `MeasureMomentsOffsetExamples.lean` | |
