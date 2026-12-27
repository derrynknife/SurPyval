Regressions by moments and by spacings: the LogNormal and the LogLogistic.

- `lognormal_loglogistic.py`: the trials quoted in
  `docs/proofs/regressions_by_moments_two_laws.rst`; `lognormal_loglogistic.txt`
  is its output with 1,000 samples (about four minutes on one processor).
- `ceiling.py`, `ceiling.txt`: whether the data can tell that a LogNormal by moments
  is held down by its ceiling, `sigma < sqrt(log N)`.

Both take a LogNormal "by moments" (`MOM`) as the one with the mean and the variance of
the *ages*. SurPyval's `how="MOM"` matches those of the logs and is the `MLE` here; so the
ceiling concerns none of its regressions. `MPS+` is SurPyval's `how="MPS"`.
