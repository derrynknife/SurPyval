# Reference values for the Wald bound of a CoxPH (NPMLE) fit to
# right-truncated exact times with no covariate (#1650): the product-limit
# estimator of the distribution in reversed time (Lynden-Bell 1971), with
# Greenwood's variance (Keiding and Gill 1990, Section 3a, Theorem 5.1 and
# Section 3b; Lagakos, Barraj and De Gruttola 1988). Printed, and recorded
# as constants in
# surpyval/tests/univariate/regression/test_cox_npmle_wald.py.
# Generated with R 4.3.3 and survival 3.5.8.
#
#     Rscript scripts/reference/reference_r_truncated_product_limit.R
#
# A unit is seen only if its time T is at most its truncation time R.
# Reversing time about M (u = M - t) makes it left truncated: it enters at
# M - R and fails at M - T, and survfit's counting-process Kaplan-Meier is
# the product-limit estimator in reversed time. Its survival at u = M - t
# is P(T < t), so F(t) = P(T <= t) is read at a t that is not an event
# time. survfit's risk set at a reversed event time M - s is
# {M - R < M - s <= M - T}, i.e. T <= s < R: the data have no R equal to
# an event time, so this is Lynden-Bell's T <= s <= R. conf.type =
# "log-log" is the interval of the reversed-time survival on the log-log
# scale, std.err the Greenwood standard error of its log.
library(survival)

M <- 100
show <- function(label, T, R, at) {
  fit <- survfit(Surv(M - R, M - T, rep(1, length(T))) ~ 1,
                 conf.type = "log-log", conf.int = 0.95)
  s <- summary(fit, times = M - at, extend = TRUE)
  # (summary sorts the times: t = M - time)
  for (k in seq_along(s$time)) {
    cat(label, "t", format(M - s$time[k]), "F",
        format(s$surv[k], digits = 17),
        "se_log", format(s$std.err[k] / s$surv[k], digits = 17),
        "lower", format(s$lower[k], digits = 17),
        "upper", format(s$upper[k], digits = 17), "\n")
  }
}

T <- c(2.291, 2.114, 0.666, 1.684, 0.145, 0.556, 0.071, 3.612, 6.455,
       7.201, 4.33, 8.163, 2.942, 4.157, 0.262, 0.393, 2.126, 1.082, 3.39,
       1.213, 6.289, 0.806, 1.936, 0.311, 1.212, 0.258, 1.863, 7.781,
       4.148, 5.964)
R <- c(7.145, 7.025, 1.2, 1.72, 5.563, 6.623, 13.544, 7.429, 12.187,
       8.565, 8.048, 10.914, 9.352, 12.741, 13.841, 1.83, 2.665, 3.088,
       11.236, 11.217, 13.906, 13.998, 3.191, 10.334, 13.628, 2.454, 9.221,
       13.659, 11.504, 9.468)
show("distinct", T, R, c(0.1, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 8.0))
# Ties: the times down to a quarter, plus 0.01 (still below R, and no R
# at an event time).
T2 <- floor(T * 4) / 4 + 0.01
stopifnot(all(T2 < R), !any(R %in% T2))
show("ties", T2, R, c(0.2, 0.7, 1.2, 2.2, 3.2, 5.2, 7.2, 7.9))
