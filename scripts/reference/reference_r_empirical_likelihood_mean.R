# Reference values for the empirical-likelihood bounds of a Kaplan-Meier
# fit's restricted mean and mean, rmst(..., method="lr") and
# mean_cb(..., method="lr") (#1649). Printed, and recorded as constants in
# surpyval/tests/univariate/nonparametric/test_empirical_likelihood_mean.py.
# Generated with R 4.3.3, survival 3.5.8 and emplik 1.3.3.
#
#     Rscript scripts/reference/reference_r_empirical_likelihood_mean.R
#
# The statistic is emplik's el.cen.EM2: the censored-data empirical
# likelihood of the mean int g dF, maximised by EM. EM2 runs a fixed
# number of iterations (maxit), so it is run to maxit = 20000, past the
# point where -2LLR changes in its 10th digit (checked below by halving
# maxit). emplik "change[s] the d for the largest observation to 1 (even if
# it is right censored)", so that the maximum is a distribution; for the
# restricted mean that is the mass past the data at g = tau.
#
# 1. survival::aml (23 units, ties, the last censored), the restricted mean
#    to tau = 40, g(t) = min(t, 40): -2LLR at five values, and the 95%
#    interval's ends, the values where -2LLR = qchisq(0.95, 1), by uniroot
#    to 1e-10.
# 2. Twelve units, the last an event (the Kaplan-Meier reaches 0), the
#    mean, g(t) = t: the same.
# 3. No censoring: el.test, Owen's (1988) empirical likelihood of a mean.
library(survival)
library(emplik)

stat <- function(x, d, f, mu, maxit = 20000) {
  el.cen.EM2(x, d, fun = f, mu = mu, maxit = maxit)$`-2LLR`
}
q <- qchisq(0.95, 1)
show <- function(label, x, d, f, at, est, lo_from, hi_to) {
  for (mu in at) {
    a <- stat(x, d, f, mu)
    b <- stat(x, d, f, mu, maxit = 10000)
    cat(label, "mu", format(mu), "-2LLR", format(a, digits = 17),
        "(maxit/2 differs by", format(abs(a - b), digits = 3), ")\n")
  }
  g <- function(mu) stat(x, d, f, mu) - q
  lo <- uniroot(g, c(lo_from, est), tol = 1e-10)$root
  hi <- uniroot(g, c(est, hi_to), tol = 1e-10)$root
  cat(label, "lower", format(lo, digits = 17), "upper",
      format(hi, digits = 17), "\n")
}

f40 <- function(t) pmin(t, 40)
km <- survfit(Surv(time, status) ~ 1, data = aml)
est <- summary(km, rmean = 40)$table[["rmean"]]
cat("aml rmst40", format(est, digits = 17), "\n")
show("aml", aml$time, aml$status, f40, c(15, 20, 25, 30, 35), est, 12, 39)

x <- c(2, 3, 5, 6, 8, 9, 11, 13, 14, 17, 19, 22)
d <- c(1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1)
fid <- function(t) t
w <- WKM(x, d)
est <- sum(w$times * w$jump)
cat("twelve mean", format(est, digits = 17), "\n")
show("twelve", x, d, fid, c(8, 10, 12, 14, 16), est, 3, 21.9)

y <- c(1.2, 3.4, 2.2, 5.1, 0.7, 4.4, 2.9, 3.3)
for (mu in c(2, 2.5, 3.5, 4)) {
  cat("owen mu", format(mu), "-2LLR",
      format(el.test(y, mu)$`-2LLR`, digits = 17), "\n")
}
