# A second look at recurrent events with a frailty (d223e2656)

- `same_likelihood.py SEED`, `same_likelihood_more.py SEED`: is what the proof
  bounds the likelihood that the fit maximised? Differences between random
  parameters, for processes, covariates, clusters, windows, late entry, splines
  and event types.
- `slopes_off.py SEED`: heights with slopes put off by what they allow for; then
  the slopes' own error, in standard errors, against 40 digits.
- `slopes_lognormal.py slopes_off.py SEED`: the same error for the log-normal, by
  the number of clusters and the variance.
- `second_factor.py SEED`: how far the best log exposure and the variance move
  over the stretches of a cover.
- `peaks_by_own_quadrature.py LAW K R B E`: the peaks over the variance, for the
  three laws.
