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
