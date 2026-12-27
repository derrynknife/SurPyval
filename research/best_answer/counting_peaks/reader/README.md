# Checks of the counted peaks

- `scan.py FOLDER ex` or `scan.py FOLDER FROM TO`: the count of
  `count_peaks.py` (in FOLDER) beside a scan of the ridge written apart from
  it. Seeds 61000 + the sample's number.
- `t7.py`: the values of the Weibull with three peaks, in 30 digits (needs
  mpmath).
- `beat.py FROM TO`: points that `ceiling.py` proves the best (it, `ball.py`
  and `count_peaks.py` beside it), against a search by a likelihood written
  apart. Seeds 81000 + the sample's number.
- `defs.py`: the Lean definitions of the data and the likelihood, written out in
  Python, beside the package. Seeds 71000 + the sample's number.
- `beatg.py FROM TO`: as `beat.py`, for the Gompertz. Seeds 83000 + the
  sample's number.
- `lean_ph.py`: the Lean definitions of a Weibull regression beside `WeibullPH`,
  and the Lean conditions for a best answer without windows beside `fit()`. Run
  beside `defs.py`.

## Theorem 10b, and the Normal (13 to 15)

Need scipy and mpmath; the `normal_` ones need `normal_ceiling.py` on the path.

- `t10b.py`: the bend and the gain of Theorem 10b on 1,500 samples; and a stretch on which z_J is not monotone in b.
- `normal_bounds.py`: the pieces and both ends against an own ridge (176, 138 and 170 bounds, none too low).
- `normal_whole.py`: 35 proven fits against an own scan (none passed), and none proven 0.001 too low.
- `normal_rule.py`: the 120-point rule. The means are right to 1e-12, the mean of |f|^3 to 2e-6 only.
- `middle_rule.py`: Theorem 3 of `ph_one_curve.rst`, row by row.
- `code_bounds.py`: the package's `_curve_ceiling.py`: 570 strips, 411 small ends and 199 large ends against an own ridge, none too low.
- `right_truncation.py`: Theorem 17 of `truncated_regressions.rst` beside `Weibull.fit` and `WeibullPH.fit`, 258 samples.
- `five_a.py`: Theorem 5a of `ph_one_curve.rst` from the density.
- `every_limit.py`: the examples of Corollaries 10 and 11 of `truncated_regressions.rst`, and 4,300 limits of Theorem 18 against members far along each way.
