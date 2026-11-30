# Reference results from R for the rank-based semi-parametric AFT model,
# surpyval.RankAFT (rank_weights "gehan" and "logrank").
#
# Writes surpyval/tests/reference/data/rank_aft_r.json, which
# surpyval/tests/univariate/regression/test_rank_aft.py::
# test_against_r_rank_aft reads. Generated with R 4.3.3, aftgee 1.2.1 and
# survival 3.5.8.
#
#     Rscript scripts/reference/reference_r_rank_aft.R
#
# aftsrr(eqType = "is") solves the induced-smoothed estimating function
# with a fixed smoothing covariance, sigma0 / n with sigma0 the identity
# by default. RankAFT smooths with the estimate's own covariance (updated
# to the sandwich), so the two default fits differ by more than rounding.
# The test compares them where they agree: SurPyval's smoothed root with
# its smoothing held at aftgee's, identity / n. tol = 1e-12 makes
# aftgee's solver (dfsane) stop at the root to about 1e-12.
#
# For each case: its rows, the rank weights, the coefficients (R's sign,
# the slope of log time, the negative of SurPyval's) and, for Gehan, the
# closed-form sandwich standard errors (se = "ISCF"). aftgee's closed form
# for log-rank is not used (on lung it gives standard errors about 150
# times the bootstrap's), nor ISMB (a multiplier bootstrap, random).
#
# aftgee's smoothed log-rank function leaves each event out of its own
# risk set: the pair (i, i) has 0 / 0, which it replaces by 0 (as any pair
# with equal residuals and equal covariates). RankAFT keeps it (the risk
# set is every j with e_j >= e_i). The Gehan function is the same either
# way (such a pair adds Z_i - Z_j = 0), the log-rank root is not; the test
# checks a written-out smoothed log-rank function against both.

suppressPackageStartupMessages({
    library(survival)
    library(aftgee)
    library(jsonlite)
})

cases <- list()

add_case <- function(name, time, status, X, weights) {
    df <- data.frame(time = time, status = status, X)
    form <- as.formula(
        paste("Surv(time, status) ~", paste(colnames(X), collapse = " + "))
    )
    se <- if (weights == "gehan") "ISCF" else "NULL"
    fit <- aftsrr(form, data = df, rankWeights = weights, eqType = "is",
                  se = se, control = list(tol = 1e-12))
    stopifnot(fit$convergence == 0)
    case <- list(
        x = time,
        delta = status,
        Z = unname(as.matrix(X)),
        rank_weights = weights,
        smoothing = "identity / n",
        coef = unname(fit$beta),
        software = paste("aftgee", packageVersion("aftgee")),
        call = sprintf(paste0("aftsrr(Surv(time, status) ~ ., rankWeights = ",
                              "'%s', eqType = 'is', se = '%s', control = ",
                              "list(tol = 1e-12))"), weights, se)
    )
    if (weights == "gehan") case$se <- unname(sqrt(diag(fit$covmat$ISCF)))
    cases[[paste0(name, "-", weights)]] <<- case
}

# survival::lung, complete cases of age and sex; status 2 is a death.
lung_cc <- na.omit(survival::lung[, c("time", "status", "age", "sex")])
for (w in c("gehan", "logrank")) {
    add_case("lung", lung_cc$time, as.integer(lung_cc$status == 2),
             lung_cc[, c("age", "sex")], w)
}

# Simulated: Weibull lives with a binary and a uniform covariate, uniform
# censoring, times rounded to one decimal (ties).
set.seed(20261127)
N <- 150
z1 <- rbinom(N, 1, 0.5)
z2 <- round(runif(N, -1, 1), 4)
t_ <- exp(1 + 0.5 * z1 - z2 + 0.5 * log(rexp(N)))
cc <- runif(N, 1, 15)
x <- round(pmin(t_, cc), 1)
st <- as.integer(t_ <= cc)
for (w in c("gehan", "logrank")) {
    add_case("simulated", x, st, data.frame(z1 = z1, z2 = z2), w)
}

out <- list(cases = cases, R = R.version.string)
path <- file.path("surpyval", "tests", "reference", "data", "rank_aft_r.json")
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, pretty = TRUE), path)
cat("wrote", path, "\n")
