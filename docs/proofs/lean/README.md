# Machine-checked proofs

[Lean](https://lean-lang.org) checks every step of the proofs in this folder. What is left to a reader is whether a
theorem says what it should: its statement and the definitions in it.

- `SurpyvalProofs/Definitions.lean`: the data, the Weibull and its log-likelihood as in SurPyval, and what a peak and a best
  answer are. All theorems on the Weibull use it, so it is the part to compare with the package.
- `SurpyvalProofs/Row.lean`, `row_concave`: one unit whose age is known to be in a range, seen only because it is in a
  window. The log of that chance is concave in the rate. With `u = x^beta` and the rate `alpha^(-beta)` this is a Weibull at a
  held shape. It is one row, and the range and the window both have an end. Concave does not say that there is a highest
  point: the log can be level, or rise all the way to the rate 0.
- `SurpyvalProofs/Rate.lean`: a Weibull at a held shape, for every kind of row in every window. What a row adds to the
  log-likelihood is concave in the rate `alpha^(-beta)` (`row_concave_rate`), and so is the sample's (`sample_concave_rate`). It is
  strictly concave with one failure at a known age, or one range narrower than its window, but for a unit still running in a
  window without an end, which adds a straight line (`sample_strict_rate`). If some row says something, the log-likelihood
  rises strictly up to one best rate and falls strictly from there on, or it is strictly monotone (`rate_shape`). It does not
  say which, nor anything on two shapes.
- `SurpyvalProofs/Ridge.lean`: Theorem 1 (a) and (b) of `counting_peaks.rst`, for any function of two numbers. Where the
  second number has at most one best value at each value of the first, the peaks are one to one with those of the curve of
  the best values (`isPeak_iff`, `peaks_bijOn`; `isTop_iff` for tops).
- `SurpyvalProofs/Strip.lean`: a point higher than all of two lines, and between them, gives a peak between them
  (`Concave2.exists_peak`), for a function that is analytic and strictly concave in the second number with a highest value in it.
- `SurpyvalProofs/Between.lean`: the same for the log-likelihood of a Weibull on any data (`exists_peak_between`).
- `SurpyvalProofs/ManyPeaks.lean`, `many_peaks`: Theorem 8 of `counting_peaks.rst` for the Weibull. For every `K` there are data,
  whole numbers of units found failed and units still running, on which the likelihood has at least `K` peaks: `K` different
  points, each higher than every other point near it.

With Lean installed, `lake exe cache get` and `lake build` check them. `#print axioms` at the end of a file must not
name `sorryAx`, which would stand for a step left out.
