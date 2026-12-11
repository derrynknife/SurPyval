# Reference values for the bootstrap refits of the Cox model
# (CoxPH.cb(method='bootstrap')), printed for
# surpyval/tests/reference/test_cox_bootstrap.py.
#
#     Rscript scripts/reference/reference_r_cox_bootstrap.R
#
# A bootstrap's random draws cannot be matched to R's, so the resamples
# here are fixed: resample b (b = 0, ..., 5) of the N = 432 Rossi units
# takes, for j = 0, ..., N - 1, the unit (j^2 (b + 3) + 7 j + b) mod N (a
# 0-based row of surpyval/datasets' Rossi data, with repeats). Each
# resample is refitted by R's own estimator, and its curve at the times
# and covariates below printed: the model's refit of the same rows must
# give the same.
#
# - CoxPH: survival::coxph(Surv(week, arrest) ~ fin + age + prio), Efron
#   ties; its coefficients, and survfit's survival at weeks 20 and 52 for
#   fin = 1, age = 25, prio = 3.
#
# timereg's aalen and cox.aalen are not used: they take one event per time
# and break tied times at random, and a resample's repeated units are tied
# (reference_r_cox_aalen.R compares the full-data estimates on untied
# times; the refits of AalenAdditive and CoxAalen are checked against
# their own fit of the rows drawn).
suppressPackageStartupMessages({
  library(survival)
})
cat("R ", R.version$major, ".", R.version$minor, " survival ",
    as.character(packageVersion("survival")), "\n", sep = "")

rossi <- read.csv("surpyval/datasets/rossi.csv")
N <- nrow(rossi)
show <- function(label, v) {
  cat(label, " = [", paste(sprintf("%.12g", v), collapse = ", "), "]\n",
      sep = "")
}

for (b in 0:5) {
  j <- 0:(N - 1)
  rows <- (j^2 * (b + 3) + 7 * j + b) %% N + 1
  d <- rossi[rows, ]
  cox <- coxph(Surv(week, arrest) ~ fin + age + prio, data = d,
               ties = "efron")
  s <- summary(survfit(cox, newdata = data.frame(fin = 1, age = 25,
                                                 prio = 3)),
               times = c(20, 52))
  show(sprintf("cox_beta[%d]", b), coef(cox))
  show(sprintf("cox_sf[%d]", b), s$surv)
}
