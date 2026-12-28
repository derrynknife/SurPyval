# Weights that differ and the direct fits

Read at 6c795e9a3. Each script is run with the package on `PYTHONPATH`.

- `families.py PART SECONDS OUT`: random weights by six one-sample families, with
  zeros and late entries, against a likelihood and a climb of its own.
- `doors.py`: the models that take weights, with a count of the direct one-sample
  solutions taken inside each.
- `coin.py`: failures alike far from their middle, where the answer without the
  weights has the same likelihood with them.
- `regressions.py SECONDS`: the direct Weibull regressions with weights that differ,
  the robust covariance included.
- `two_failures.py`: two failures and equal weights, whose robust covariance is singular.
