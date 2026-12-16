# Reference values from R for BuckleyJames's Wald bound,
# param_cb(method="wald"): Buckley and James's (1979) variance of the
# slopes, which rms::bj reports as `var` (sigma^2 times the inverse of the
# observed rows' cross-product matrix, sigma^2 their residuals' variance
# on sum(status) - p - 1 degrees of freedom).
#
# Prints the values that surpyval/tests/univariate/regression/
# test_buckley_james.py holds as constants. Generated with R 4.3.3, rms
# 6.7.1 and survival 3.5.8.
#
#     Rscript scripts/reference/reference_r_buckley_james.R
#
# The data: surpyval/datasets/rossi.csv (the Rossi recidivism data),
# log(week) on fin, age and prio, an arrest the event. rms::bj stops on a
# cycle of period 3 here and averages it; SurPyval's iteration resolves a
# two-cycle, so the two coefficient vectors differ by about 1e-4. The test
# therefore evaluates Buckley and James's variance at R's coefficients.

suppressMessages(library(rms))
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
rossi <- read.csv(file.path(here, "..", "..", "surpyval", "datasets",
                            "rossi.csv"))
f <- bj(Surv(week, arrest) ~ fin + age + prio, data = rossi,
        control = list(eps = 1e-12, iter.max = 200))
cat("coef:\n")
print(coef(f), digits = 17)
cat("var (the slopes' block):\n")
print(f$var[-1, -1], digits = 17)
cat("stats:\n")
print(f$stats, digits = 17)
