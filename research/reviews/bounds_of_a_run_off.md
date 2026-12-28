# Likelihood-ratio bounds of a fit that has run off

Of a fit said to have no finite maximum, `param_cb(..., method="likelihood-ratio")`
can give an end that is too near. The searches take their steps from the fit's
covariance, and where the fit ran off that can have a negative variance: it is
rounding. `LikelihoodRegion` (`univariate/regression/_likelihood_ratio.py`)
goes on without a covariance that is not finite, but takes one with a negative
variance as it is. Nothing was changed for 0.37; this is what was tried.

The samples are cases of `two_versions_regressions.py` (branch
`claude/release-beside-036-regressions`; `show FAMILY NUMBER` prints the call,
with `BASELINE=...` in the environment not set). The profile is the deviance
of the fit with the parameter held, to be 3.8415 at an end.

| Sample | Parameter, end | 0.36 | Now | No covariance | Own size | Profile |
| --- | --- | --- | --- | --- | --- | --- |
| Frailty 57 (Gompertz) | theta, lower | 0.03968 | **0.05894** | 0.03968 | 0.03968 | 3.839 at 0.0397, 1.886 at 0.0589 |
| PH 32 (Normal) | sigma, lower | 20.799 | **4135.8** | **4135.8** | 21.114 | 3.718 at 21.11, 0.000 at 4135.8 |
| PH 7 (Weibull) | alpha, lower | 99.495 | 99.495 | **0** | 99.495 | 3.841 at 99.5 |
| PH 37 (LogNormal) | mu, lower | **-inf** | 7.572 | 7.572 | **-inf** | 4.54 at 7.572, 34.5 at 7 |
| AFT 59 (Normal) | sigma, lower | 4371.8 | 4371.8 | 4371.8 | **5125.3** | 3.841 at 4371.8, 2.751 at 5125 |

In bold what is wrong. "Own size" keeps the covariance, but gives a parameter
with a negative variance its own size as its standard error, uncorrelated. No
one way is right on all five.

The user is told at every one of these fits, on this version, that there is no
finite maximum; at the bound itself only of PH 32 ("not confirmed as the
region's extreme"). Of PH 7 the warning at the bound is of its upper end.

To let the profile choose (search with the covariance as it is and with the
own size, hold the parameter at both ends, keep the end nearer to the level)
would be right on these. The second search alone takes 8 to 63 s of processor
time on them, and more than 79 on PH 182 and AFT 2.

What seems to be wanted is a scale in the search's own coordinates (the log of
a parameter with one bound) where the covariance has none, in
`surpyval/_likelihood_ratio/`.

How common: of the first 200 PH regressions 11 have such a covariance, and of
the first 300 parametric frailty fits (of a gamma or lognormal frailty) 22.
Of the bounds of the frailty fits that move with the scale, by the profile
(Nelder-Mead from four starts, so an upper limit of the deviance):

| Sample | Parameter, end | Now | Right | Remark |
| --- | --- | --- | --- | --- |
| 57 | theta, lower | 0.0589 | 0.0397 | 0.36 had it right |
| 82 | theta, upper | 0.0306 | 0.0460 or more | the same in 0.36 |
| 82 | beta, lower | 20.56 | 16.26 or less | the same in 0.36 |
| 177 | theta, upper | 0.0000395 | between that and 0.001 | the same in 0.36 |
| 134 | mu, upper | 2.224 | 1.837 | too far, the same in 0.36 |
| 1, 251 | coef_0, sigma | right | | the other scales spoil them |
| 228, 269 | coef_0, sigma | | | not settled |

All of these fits say that no verified, or no finite, maximum was found.

## Slow bounds

Seven of some 780 regressions had a likelihood-ratio bound more than 3 times
and more than 10 s slower than in 0.36, in seconds of processor time. All are
of rows cut off on both sides.

| Sample | Bound | 0.36 | Now | Answer |
| --- | --- | --- | --- | --- |
| PH 18 (LogLogistic) | coefficient | 22 | 339 | the same |
| AcceleratedLife 57 | coefficient | 13 | 247 | [-inf, -8.3e9], now [-inf, inf] |
| PO 37 (Gompertz) | coefficient | 8 | 171 | [-inf, inf] in both |
| PH 37 (LogNormal) | coefficient | 13 | 108 | [-inf, inf], now [-inf, -0.0128] |
| Distributional 2 | sf | 2 | 49 | nan, now a bound |
| PH 32 (Normal) | coefficient | 5 | 28 | the same |
| PH 38 (LogLogistic) | sf | 1 | 21 | [0, 0], now [0, 1] |

A look at the likelihood of PH 18 takes 2.1 ms for 0.93: about 15 calls of the
model's functions, each over the few rows that need it, since the windows keep
their digits. The same call comes twice in 15, so keeping them saves little.
