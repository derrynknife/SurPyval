# other_measures.rst in Lean: moments, and the offset of a plot

A member of a family is a measure on the ages. Its mean, variance and skewness are integrals of that measure: no formula for a moment is taken as given.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Theorem 4 | The equations of the mean and the variance have exactly one solution; for the BirnbaumSaunders if and only if `v < 5 m²`, as always with six units or fewer; of the mean alone for the Exponential and the Rayleigh. | ages with counts or weights above 0 that are not all the same (above 0 for a life, inside (0, 1) for the Beta); for one number also all the same | `moments_place_spread`, `moments_life`, `moments_lognormal`, `moments_beta`, `moments_birnbaum_saunders`, `moments_one_number` | `OtherMeasuresMoments` | |
| Lemma B | An increasing convex function that is not a straight line makes a law more skewed. | any law on an open interval with a chance above 0 for each stretch of it and none for a single value; third moments | `skewness_rises` | `OtherMeasuresSkewness` | |
| Theorem 5 | With an offset the mean, the variance and the skewness have exactly one solution if the skewness is above that of the log of the age, and none otherwise; for the Exponential and the Rayleigh those of the mean and the variance always one, that starts at the page's age. | any mean, a variance above 0, any skewness | `weibull_offset_moments`, `lognormal_offset_moments`, `loglogistic_offset_moments`, `gamma_offset_moments`, `exponential_offset_moments`, `rayleigh_offset_moments` | `OtherMeasuresMomentsOffset`, with `OtherMeasuresSkewnessPowers` and `OtherMeasuresSkewnessStarts` | that `-12 √6 ζ(3) / π³` is `-1.1395` in decimals |
| Theorem 3 | On a piece of the offsets no correlation of a plot is above `cos max(0, θ - arcsin(\|R\| / ℓ))`. | any plot, ages perhaps tied; `θ` and `ℓ` any numbers that are at most the angle and the length for every `k` in [0, 1] | `plot_piece_ceiling` | `OtherMeasuresPlotCeiling`, with `OtherMeasuresPlotScale` | |
| After Theorem 3 | The same on the last piece, up to the first plotted age; and with the page's condition on `N(0)` the correlation falls all over a first piece, so that no offset of it is best. | the same | `plot_last_piece`, `plot_first_piece_falls`; the slope that decides `hasDerivAt_corr` | `OtherMeasuresPlotCeiling` | that a run of the code covers all pieces, the formula for the least angle, and the rounding |
| Theorem 31 | For each number of plotted ages there is a number that the peaks over the offsets are never more than. | any plot with failures at three ages or more | `plot_peaks_bounded`; the claim in its proof `zeros_bounded` | `OtherMeasuresPlotPeaks`, `OtherMeasuresPlotZeros` | |

**Found on the page.** Nothing false.

**Proofs that are not the page's.**
- *Lemma B* has no distribution functions and no integration by parts. With equal means and variances `k(x) - x` changes its sign at two places `c1 < c2`; and `k³ - x³` less a mix of
  `k² - x²` and `k - x` is the integral of `3 (t - c1)(t - c2)` from `x` to `k(x)`, which is never below 0.
- *Theorem 5, no upper limit*: a Weibull's and a LogNormal's skewness is at least `r - 3 / r`, with `r² = E X² / (E X)²`, since `(E X²)² ≤ E X · E X³`. No Stirling formula is needed.
- *Theorem 5, where the Weibull's begins*: the third central moment of the log is read from the powers of `log Γ(1 + 2t) - 2 log Γ(1 + t)` (Lemma 3 of direct_moments_and_spacings.rst).

- *Theorem 31, the claim*: the functions before the products of logs are polynomials, after multiplying by the product of all `x_i - γ`, which is above 0 there. Where the slope of the quotient is 0
  throughout, the function would be 0 on a stretch, and then everywhere, as it is analytic.

**How it is put.** In Theorem 3 `onScale x m s` is the page's `u(s)`, `halfWay` its `R`, `size` a plain length, `spread` a length about the mean, and `turn` the angle, the arccos of the correlation.
`corr_onScale` says that `u(s)` has the correlation of the plot at the offset `m - 1 / s`, and at `s = 0` that of the ages themselves. In Theorem 31 a peak is any local maximum.

`OneAbove Q g0` says: for every mean, every variance above 0 and every `g` there are an offset, a scale and a shape whose law has these three if and only if `g0 < g`, and never two.
The scale and the shape are the package's `alpha` and `beta`; a LogNormal's are `exp mu` and `1 / sigma`. A LogLogistic of a shape of 3 or less has no third moment, and is no solution: that is
proven too. Whether the offset is before the first failure is a comparison with a formula, and is not part of the theorem.

**Tried against the package**, version of 29 December: 120 random samples of 12 ages, `how="MOM"` with an offset, six families. Where `maximum_check()` says that there is a best answer, the parameters put into the
moments of the Lean files give the sample's mean, variance and skewness to 2e-4 (the search's own tolerance), and for the Exponential and the Rayleigh the formulas of the theorem to 4e-6.
