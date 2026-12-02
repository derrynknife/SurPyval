# Reference results from R for surpyval.BinomialRegression, for
# surpyval/tests/reference/test_binomial_regression.py.
#
# Prints the values as a Python dictionary, which the test keeps inline
# (the data are the test's own literals). Run from the repository root:
#
#     Rscript scripts/reference/reference_r_binomial_regression.R
#
# Written with R 4.3.3 (stats only). Nothing is random, so re-running
# prints the same values.
#
# What each reference is, for each data set and link (logit, probit,
# cloglog):
#
# * glm(cbind(failures, demands - failures) ~ ., family = binomial(link))
#   with glm.control(epsilon = 1e-14, maxit = 200): the coefficients,
#   vcov() (the inverse Fisher information, which summary.glm reports),
#   logLik(), AIC(), BIC(), deviance(), the null deviance and the
#   predicted probability at a new row;
# * the likelihood-ratio (profile) bounds, two-sided 95%, on one
#   coefficient and on the probability at the new row: the values at
#   which the profile deviance is qchisq(0.95, 1) above the minimum,
#   found by uniroot (tol 1e-13) on glm.fit refits with the coefficient
#   held through an offset. For the probability the covariates are
#   centred at the new row, so the intercept is the linear predictor
#   there. (MASS's confint.glm interpolates a spline through the
#   profile, which is accurate to about 1e-4 only.)

ctl <- glm.control(epsilon = 1e-14, maxit = 200)

profile_bounds <- function(X, y, m, link, j, alpha = 0.05) {
  fam <- binomial(link)
  full <- glm.fit(X, y / m, weights = m, family = fam, control = ctl)
  est <- full$coefficients[j]
  se <- sqrt(diag(chol2inv(qr.R(full$qr))))[j]
  crit <- qchisq(1 - alpha, 1)
  gap <- function(t) {
    rest <- X[, -j, drop = FALSE]
    fit <- glm.fit(rest, y / m, weights = m, offset = t * X[, j],
                   family = fam, control = ctl)
    fit$deviance - full$deviance - crit
  }
  side <- function(dir) {
    step <- se
    while (gap(est + dir * step) < 0) step <- 2 * step
    uniroot(gap, sort(c(est, est + dir * step)), tol = 1e-13)$root
  }
  c(side(-1), side(1))
}

fmt <- function(v) {
  paste0("[", paste(sprintf("%.17g", v), collapse = ", "), "]")
}

report <- function(name, data, new, j) {
  y <- data$failures
  m <- data$demands
  Z <- as.matrix(data[, setdiff(names(data), c("failures", "demands")),
                      drop = FALSE])
  X <- cbind(1, Z)
  z0 <- as.numeric(new)
  X0 <- cbind(1, sweep(Z, 2, z0))
  for (link in c("logit", "probit", "cloglog")) {
    fit <- glm(cbind(failures, demands - failures) ~ .,
               family = binomial(link), data = data, control = ctl)
    eta <- sum(c(1, z0) * coef(fit))
    p <- binomial(link)$linkinv(eta)
    coef_lr <- profile_bounds(X, y, m, link, j)
    eta_lr <- profile_bounds(X0, y, m, link, 1)
    cat(sprintf('    ("%s", "%s"): {\n', name, link))
    cat("        \"coef\": ", fmt(coef(fit)), ",\n", sep = "")
    cat("        \"vcov\": ", fmt(as.vector(vcov(fit))), ",\n", sep = "")
    cat("        \"loglik\": ", sprintf("%.17g", as.numeric(logLik(fit))),
        ",\n", sep = "")
    cat("        \"aic\": ", sprintf("%.17g", AIC(fit)), ",\n", sep = "")
    cat("        \"bic\": ", sprintf("%.17g", BIC(fit)), ",\n", sep = "")
    cat("        \"deviance\": ", sprintf("%.17g", deviance(fit)), ",\n",
        sep = "")
    cat("        \"null_deviance\": ", sprintf("%.17g", fit$null.deviance),
        ",\n", sep = "")
    cat("        \"p_new\": ", sprintf("%.17g", p), ",\n", sep = "")
    cat("        \"coef_lr\": ", fmt(coef_lr), ",\n", sep = "")
    cat("        \"p_lr\": ", fmt(binomial(link)$linkinv(eta_lr)), ",\n",
        sep = "")
    cat("    },\n")
  }
}

# Bliss (1935): beetles killed by carbon disulphide, by log dose.
bliss <- data.frame(
  dose = c(1.6907, 1.7242, 1.7552, 1.7842, 1.8113, 1.8369, 1.8610, 1.8839),
  failures = c(6, 13, 18, 28, 52, 53, 61, 60),
  demands = c(59, 60, 62, 56, 63, 59, 62, 60)
)

# Valves' failures to operate on demand, by temperature, age and type.
valves <- data.frame(
  temp = c(20, 25, 30, 35, 40, 45, 20, 25, 30, 35, 40, 45),
  age = c(1, 3, 5, 2, 4, 6, 2, 4, 1, 5, 3, 6),
  type = c(0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1),
  failures = c(1, 2, 4, 3, 4, 7, 0, 1, 2, 3, 2, 5),
  demands = c(120, 95, 140, 110, 80, 100, 130, 90, 150, 105, 85, 115)
)

cat("R_VALUES = {\n")
report("bliss", bliss, c(dose = 1.8), 2)
report("valves", valves, c(temp = 50, age = 2, type = 1), 2)
cat("}\n")
