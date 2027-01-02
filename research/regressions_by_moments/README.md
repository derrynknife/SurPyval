# Weibull regressions by moments and by spacings

`checks.py` tries each theorem of `docs/proofs/regressions_by_moments.rst`
against numbers, with the solver in
`surpyval/univariate/regression/_direct_moments.py`:

- the equations of moments hold to 1.3e-15 of their terms; nine steps at most,
  seven in the median; the error bound of one look is never broken and reached
  to 0.999, that of a step to 0.92;
- the coefficients are those of `ExponentialAFT.fit` to 1.4e-6 (its search's
  tolerance);
- ages that the covariates explain are seen as such in every one of about 2,000
  samples, and never where they were moved by 1e-9;
- the shapes are those of the one-sample fits of the ratios;
- the spacings of all units in one line have a peak in each cell (9, 27 and 44
  cells for 5, 8 and 10 units);
- other units of the ages and the covariates, and proportional hazards, agree to
  4e-12.

`beside_likelihood.py`: bias and spread beside maximum likelihood, 2,000 samples
each, two covariates. Shape over the true one (moments, spacings, likelihood),
its spread in the same terms, and the spread of a coefficient (moments,
likelihood):

      0.7     20 | 1.325 1.012 1.162 (+- 0.006) | 0.257 0.207 0.241 | 0.3994 0.3948 | bias of these at most 0.0012
      0.7     60 | 1.123 0.985 1.045 (+- 0.003) | 0.146 0.106 0.112 | 0.1995 0.1972 | bias of these at most 0.0064
      0.7    200 | 1.043 0.987 1.011 (+- 0.002) | 0.085 0.056 0.057 | 0.1040 0.1028 | bias of these at most 0.0066
      1.0     20 | 1.209 1.001 1.154 (+- 0.005) | 0.237 0.202 0.237 | 0.2723 0.2726 | bias of these at most 0.0132
      1.0     60 | 1.074 0.985 1.047 (+- 0.003) | 0.127 0.105 0.112 | 0.1350 0.1352 | bias of these at most 0.0033
      1.0    200 | 1.024 0.989 1.013 (+- 0.002) | 0.071 0.056 0.057 | 0.0717 0.0717 | bias of these at most 0.0007
      2.0     20 | 1.141 0.996 1.161 (+- 0.005) | 0.221 0.195 0.231 | 0.1350 0.1331 | bias of these at most 0.0018
      2.0     60 | 1.041 0.980 1.047 (+- 0.002) | 0.110 0.104 0.111 | 0.0706 0.0687 | bias of these at most 0.0031
      2.0    200 | 1.012 0.988 1.014 (+- 0.001) | 0.057 0.055 0.057 | 0.0370 0.0354 | bias of these at most 0.0011
      3.5     20 | 1.131 0.984 1.159 (+- 0.005) | 0.228 0.193 0.230 | 0.0831 0.0783 | bias of these at most 0.0011
      3.5     60 | 1.036 0.975 1.046 (+- 0.002) | 0.109 0.101 0.109 | 0.0432 0.0394 | bias of these at most 0.0006
      3.5    200 | 1.011 0.987 1.014 (+- 0.001) | 0.057 0.054 0.056 | 0.0234 0.0211 | bias of these at most 0.0008

The mean of the shape over the true one, 2, with more covariates:

    20 1 moments, spacings, likelihood: [1.101 0.961 1.111]
    20 5 moments, spacings, likelihood: [1.272 1.108 1.331]
    20 10 moments, spacings, likelihood: [1.588 1.378 1.786]
    60 10 moments, spacings, likelihood: [1.117 1.049 1.146]

Time of a whole fit, in ms (median of 15; one computer):

    60 units: 4.2 6.4 61.1; the coefficients alone 0.72
    1000 units: 5.4 8.3 53.2; the coefficients alone 1.15
    30000 units: 37.3 47.9 144.9; the coefficients alone 16.54
