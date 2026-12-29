# other_measures.rst in Lean: moments

A member of a family is a measure on the ages. Its mean, variance and skewness are integrals of that measure: no formula for a moment is taken as given.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Theorem 4 | The equations of the mean and the variance have exactly one solution; for the BirnbaumSaunders if and only if `v < 5 m²`, as always with six units or fewer; of the mean alone for the Exponential and the Rayleigh. | ages with counts or weights above 0 that are not all the same (above 0 for a life, inside (0, 1) for the Beta); for one number also all the same | `moments_place_spread`, `moments_life`, `moments_lognormal`, `moments_beta`, `moments_birnbaum_saunders`, `moments_one_number` | `OtherMeasuresMoments` | |
| Lemma B | An increasing convex function that is not a straight line makes a law more skewed. | any law on an open interval with a chance above 0 for each stretch of it and none for a single value; third moments | `skewness_rises` | `OtherMeasuresSkewness` | |
| Theorem 5 | With an offset the mean, the variance and the skewness have exactly one solution if the skewness is above that of the log of the age, and none otherwise; for the Exponential and the Rayleigh those of the mean and the variance always one, that starts at the page's age. | any mean, a variance above 0, any skewness | `weibull_offset_moments`, `lognormal_offset_moments`, `loglogistic_offset_moments`, `gamma_offset_moments`, `exponential_offset_moments`, `rayleigh_offset_moments` | `OtherMeasuresMomentsOffset`, with `OtherMeasuresSkewnessPowers` and `OtherMeasuresSkewnessStarts` | that `-12 √6 ζ(3) / π³` is `-1.1395` in decimals |

**Found on the page.** Nothing false.

**Proofs that are not the page's.**
- *Lemma B* has no distribution functions and no integration by parts. With equal means and variances `k(x) - x` changes its sign at two places `c1 < c2`; and `k³ - x³` less a mix of
  `k² - x²` and `k - x` is the integral of `3 (t - c1)(t - c2)` from `x` to `k(x)`, which is never below 0.
- *Theorem 5, no upper limit*: a Weibull's and a LogNormal's skewness is at least `r - 3 / r`, with `r² = E X² / (E X)²`, since `(E X²)² ≤ E X · E X³`. No Stirling formula is needed.
- *Theorem 5, where the Weibull's begins*: the third central moment of the log is read from the powers of `log Γ(1 + 2t) - 2 log Γ(1 + t)` (Lemma 3 of direct_moments_and_spacings.rst).

**How it is put.** `OneAbove Q g0` says: for every mean, every variance above 0 and every `g` there are an offset, a scale and a shape whose law has these three if and only if `g0 < g`, and never two.
The scale and the shape are the package's `alpha` and `beta`; a LogNormal's are `exp mu` and `1 / sigma`. A LogLogistic of a shape of 3 or less has no third moment, and is no solution: that is
proven too. Whether the offset is before the first failure is a comparison with a formula, and is not part of the theorem.

**Tried against the package**, version of 29 December: 120 random samples of 12 ages, `how="MOM"` with an offset, six families. Where `maximum_check()` says that there is a best answer, the parameters put into the
moments of the Lean files give the sample's mean, variance and skewness to 2e-4 (the search's own tolerance), and for the Exponential and the Rayleigh the formulas of the theorem to 4e-6.
