# The Logistic and the LogLogistic without a search

The page docs/proofs/logistic_direct.rst read at 97bfa1255.

`theorems.py PART SECONDS`: random lines with 0 to 2 covariates and all four kinds
of row, in 300 digits. A linear programme says whether a direction agrees with
every row (Theorem 2); climbs from two starts (Theorem 3); places about the best
answer beside the two bounds of Theorem 4.

The regressions read at 7db241f5a:

- `reg.py PART SECONDS OUT`: PO(LogLogistic), LogisticPO and AFT(LogLogistic) on
  twelve kinds of data, beside the search and beside 60 digits.
- `opt.py FILE`: options, users' laws, the Weibull regressions to the bit, times.

The core and the fits without covariates read at bb2418dc0:

- `one1.py PART SECONDS OUT`: sixteen kinds of data beside the search and 80 digits.
- `oth.py FILE`, `mix.py FILE`, `eq.py`: options, bounds, saved models, mixtures,
  competing risks, regressions and equivalent times, before and after (the first
  run, on the earlier version, writes FILE).
