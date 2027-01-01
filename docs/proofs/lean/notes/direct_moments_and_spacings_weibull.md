# direct_moments_and_spacings.rst: a Weibull fitted by moments and by spacings

Read: READY at 8d761c73c

Families: Weibull

The rows are for the two-parameter Weibull. The other families of the page, and its Theorems 2, 3, 4, 6a, 7 and 8 with Lemmas 3 and 4, are not in these files.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 | `G` is convex, at most `2 t log 2` and at most `π² t² / 6`, and `G(1) = log 2`. | - | `logRatio_convex`, `logRatio_le_line`, `logRatio_le_square`, `logRatio_one` | `MeasureFiveSteps.lean` | The formulas with the digamma function, the slopes at 0 and their bounds, that `G` is strictly convex, and the sign of the third slope: the Lean proof goes by a product instead. |
| Lemma 2 | The root of `G` is concave. | - | `root_concave` | `MeasureFiveSteps.lean` | That it is strictly so; the slope at 0. |
| Theorem 1 | For every `c > 0` there is exactly one root; the five steps rise to it and never pass it; after them at most `2.3e-17` of it is missing. | Any `c > 0` | `five_steps`; that there is only one root `one_shape`; one step `one_step`; the start `start_is` | `MeasureFiveSteps.lean`, `MeasureMoments.lean` | Rounding. |
| Theorem 1 | After five steps `1 / t` is the shape of the one Weibull with the sample's mean and variance, to within `1e-16` of itself. | Failures at known ages, none below 0, not all the same | `five_steps_sample` | `MeasureFiveSteps.lean` | Rounding. |
| Theorem 5 | A climb by the product of spacings arrives at the one best answer from any start. | Any rows without windows for which there is one (cases 1 and 2 of Theorem 7 of the page on other measures) | `spacings_climb_on_line`, in the coordinates `(a, b)` of the page; `spacings_climb`, in `(alpha, beta)` | `MeasureSpacingsClimb.lean` | That both eigenvalues of the matrix of second slopes are below 0. The climb halves its step until the measure gains enough, and takes any matrices whose eigenvalues stay between two numbers above 0: that those of the page's steps do so, that the whole step is taken from some step on, and that the distance is then squared, are not proven. Lemma 5 is not in these files. |
| Theorem 6 | The log of the product of spacings in windows is the log-likelihood of made-up rows, each with a chance of at most 1 but for the exact failures. | Any rows, any windows, with one unit or more in a row of failures | `spacings_is_likelihood`, `madeUp_at_most` | `MeasureSpacings.lean` | The rows are as they are given to the measure: that the package first joins the stays of a life is not in it. |
| Theorem 6 | With any windows there is a best answer exactly if some Weibull is at least as good as every limit that the likelihood of the made-up rows can run off to, and there is no tie where one age explains every made-up row. | Any rows, any windows; some made-up row that says something (`says_iff`), else the measure is the same for every Weibull (`all_same_if_none_says`) | `spacings_best_iff_reaches_every_limit`; for a likelihood `sample_best_iff_reaches_every_limit` | `MeasureSpacings.lean` | |
