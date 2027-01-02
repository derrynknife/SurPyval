# The direct way for other regressions (after 0.37)

`docs/proofs/weibull_direct_regressions` needs of a family: minus the
log-likelihood convex in (b, a, g), and for each kind of row a bound on how
fast the log of its second slope can fall. Theorems 1 to 3 then hold as they
stand.

**LogLogistic AFT, and proportional odds of a LogLogistic.** F = 1 / (1 + e^-eta).
- by an age: log(1 + e^-eta); running: log(1 + e^eta); known age: their sum and
  - log b. With p = F the second slope is p (1 - p), and the slope of its log is
  1 - 2 p, at most 1 in size. So the number is kappa(r), as for e^eta.
- between two: F(r) - F(l) = F(r) (1 - F(l)) (1 - e^-D), so minus its log is
  log(1 + e^-r) + log(1 + e^l) - log(1 - e^-D): two of the above and a function
  of D alone, with the second slope V(D) of Lemma 2, that is (2 + D) sigma.
No part has to be left out. One short lemma; the easier of the two.

**LogNormal AFT.** eta = (y - mu) / s, b = 1 / s.
- known age: eta^2 / 2 - log b: the second slope of the first does not change.
- running: q = -log Phi(-eta), and by an age the same of -eta. With m the inverse
  Mills ratio, q'' = m (m - eta), which goes to 0 as eta goes to minus infinity
  like |eta| phi(eta): the slope of its log is about |eta| there. Needed: that it
  is at most |eta| + a constant, for all eta (not proven here).
- between two: -log of the integral of phi from l to r. Needed: a split into parts
  that are none below 0, as in Lemma 2 (not found yet; without one the rows give
  no curvature and a fit of looks alone gets no bound).

# Also after 0.37: ages near the smallest doubles

    sp.GumbelLEV.fit([1.49564749e-285, 2.89101445e-285], [-1, 0], n=[2, 3])

ends in a raw LinAlgError from the start ("SVD did not converge"). Where the
start is not worked out, `1.0 / b**2` in `_covariance`
(fitters/direct_shape.py) overflows for a scale below about 1e-155. A refusal
that says to give the ages in another unit is enough.
