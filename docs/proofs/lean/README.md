# Machine-checked proofs

[Lean](https://lean-lang.org) checks every step of the proofs in this folder. What is left to a reader is whether a
theorem says what it should: its statement and the definitions in it.

- `SurpyvalProofs/Definitions.lean`: the data, the Weibull and its log-likelihood as in SurPyval, and what a peak and a best
  answer are. All theorems on the Weibull use it, so it is the part to compare with the package.
- `SurpyvalProofs/Row.lean`, `row_concave`: one unit whose age is known to be in a range, seen only because it is in a
  window. The log of that chance is concave in the rate. With `u = x^beta` and the rate `alpha^(-beta)` this is a Weibull at a
  held shape. It is one row, and the range and the window both have an end. Concave does not say that there is a highest
  point: the log can be level, or rise all the way to the rate 0.
- `SurpyvalProofs/Ridge.lean`: Theorem 1 (a) and (b) of `counting_peaks.rst`, for any function of two numbers. Where the
  second number has at most one best value at each value of the first, the peaks are one to one with those of the curve of
  the best values (`isPeak_iff`, `peaks_bijOn`; `isTop_iff` for tops).

With Lean installed, `lake exe cache get` and `lake build` check them. `#print axioms` at the end of a file must not
name `sorryAx`, which would stand for a step left out.
