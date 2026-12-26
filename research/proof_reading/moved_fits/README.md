# Does a proof move a fit, and where to?

Paired fits of two checkouts (`PYTHONPATH`), seeds fixed.

- `pairs.py PART OUT N`, `pairs_summary.py`: 30 models, 12 kinds of data (all units
  alike, one failure among many running, ages times 1e-6 and 1e6, a held
  parameter, a law of the user's own called "Weibull", ...).
- `often.py PART N N0 N1 OUT 0`: how often a `Distributional` fit with a covariate
  on both parameters ends elsewhere, whether at a peak, and over how many powers of
  ten its second parameter goes.
- `spike.py`: ten fits that moved, with exact slopes and curvature.
- `boot.py`: the same data as a refit of a bootstrap, which is not moved.
- `line.py`: a life on a line, and the warnings of numpy that get out.
- `exc.py N OUT`: `ExcessHazard`.
- `beaten.py`: the rise in the warning, and `by` of `maximum_check()`, with weights too.
- `centred.py`: the parameters of `maximum_check()` for a fit with `center=True`, by the
  model's own functions.
- `why.py`: the rise that the warning gives beside the one of `maximum_check()`.
- `slow.py`: how long `maximum_check()` takes on them.
- `claims.py`: the sentences of a changelog draft, tried one by one.
- `ratio.py PART`: the range of the second parameter at the fit and at the higher point.
- `bound.py PART OUT`: `maximum_check()` on every small sample that says "local maximum".
- `subclass.py`: laws derived from the package's.
