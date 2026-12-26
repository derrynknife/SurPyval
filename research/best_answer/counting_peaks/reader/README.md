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
