# Reference values for the empirical-likelihood bounds of the
# non-parametric estimates, cb(..., method="lr") (#1638). Printed, and
# recorded as constants in
# surpyval/tests/univariate/nonparametric/test_empirical_likelihood.py.
# Generated with R 4.3.3, survival 3.5.8, km.ci 0.5.6 and emplik 1.3.3.
#
#     Rscript scripts/reference/reference_r_empirical_likelihood.R
#
# 1. Kaplan-Meier: km.ci(survfit, method = "grunkemeier"), Thomas and
#    Grunkemeier's (1975) likelihood-ratio interval, on survival::aml (23
#    units, ties and censoring), at every time survfit reports, 95%. km.ci's
#    own bisection stops where |-2 log R - chi2| < 1e-7, so its bounds
#    carry about 1e-8 of error.
#
# 2. Nelson-Aalen: the cumulative hazard values H with emplikH1.test's
#    -2LLR (Pan and Zhou 2002, the Poisson empirical likelihood) equal to
#    qchisq(0.95, 1), found by uniroot to 1e-13, on a set with no ties
#    (emplik reads ties as one event in the statistic; see the test). fun
#    is the indicator of t <= t0, so theta is H(t0). Not at t0 = 2:
#    there the lower bound needs a multiplier beyond emplik's search
#    ("given theta is too far away from theta0").
library(survival)
library(km.ci)
library(emplik)

fit <- survfit(Surv(time, status) ~ 1, data = aml)
ci <- km.ci(fit, conf.level = 0.95, method = "grunkemeier")
cat("aml time:", format(ci$time), "\n")
cat("aml surv:", format(ci$surv, digits = 17), "\n")
cat("aml lower:", format(ci$lower, digits = 17), "\n")
cat("aml upper:", format(ci$upper, digits = 17), "\n")

x <- c(2, 3, 5, 6, 8, 9, 11, 13, 14, 17, 19, 22)
d <- c(1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1)
q <- qchisq(0.95, 1)
for (t0 in c(6, 11, 17, 22)) {
  f <- function(t) as.numeric(t <= t0)
  risk <- sapply(x[d == 1], function(s) sum(x >= s))
  ev <- x[d == 1]
  H <- sum((1 / risk)[ev <= t0])
  g <- function(theta) emplikH1.test(x, d, theta = theta, fun = f)$`-2LLR` - q
  # Step out from H until -2LLR passes the critical value (emplik refuses
  # a theta far from its estimate, so a wide bracket cannot be given).
  a <- H * 0.999  # (emplikH1.test fails at theta = H itself)
  while (g(a) < 0) a <- a / 1.1
  b <- H * 1.001
  while (g(b) < 0) b <- b * 1.1
  lo <- uniroot(g, c(a, H * 0.999), tol = 1e-13)$root
  hi <- uniroot(g, c(H * 1.001, b), tol = 1e-13)$root
  cat("t0", t0, "H", format(H, digits = 17), "lower",
      format(lo, digits = 17), "upper", format(hi, digits = 17), "\n")
}
