# Reference results from R for surpyval.BirnbaumSaunders (shape alpha,
# scale beta, the median).
#
# Writes surpyval/tests/reference/data/r_birnbaum_saunders.json, which
# surpyval/tests/reference/test_birnbaum_saunders.py::test_against_r_vgam
# reads. Generated with R 4.3.3, VGAM 1.1.9 and survival 3.5.8:
#
# * functions_<k>: VGAM's dbisa, pbisa (both tails) and qbisa
#   (scale = beta, shape = alpha) at fixed parameters, times and
#   probabilities (fixture no_data);
# * fit_lung: the maximum likelihood fit to the lung fixture (right
#   censored; R's survival::lung), by optim on a likelihood written with
#   VGAM's dbisa and pbisa(lower.tail = FALSE, log.p = TRUE), standard
#   errors from the inverse of optimHess in the natural parameters.
#
#     Rscript scripts/reference/reference_r_birnbaum_saunders.R
#
# Needs VGAM and jsonlite. bssn (a second opinion on the distribution
# function, the skew-normal family at skewness 0) is not used: it is not
# installed where this was generated.
#
# qbisa's lower quantile is the smaller root of a quadratic, which cancels:
# its relative error is about eps * (beta / q)^2, 1.6e-10 at alpha = 8,
# p = 1e-6 (checked against 60-digit arithmetic). The test allows that.

suppressPackageStartupMessages({
    library(VGAM)
    library(jsonlite)
})

data_dir <- file.path("surpyval", "tests", "reference", "data")
if (!file.exists(file.path(data_dir, "fixtures.json"))) {
    stop("Run from the repository root (fixtures.json not found)")
}
lung <- fromJSON(file.path(data_dir, "fixtures.json"))$lung$columns

version <- as.character(packageVersion("VGAM"))
entry <- function(fixture, call, settings, values) {
    list(
        fixture = fixture,
        software = "R VGAM",
        version = version,
        call = call,
        settings = settings,
        values = values
    )
}

params <- list(c(0.05, 1), c(0.5, 10), c(1, 3), c(2.5, 200), c(8, 0.01))
t <- c(0.01, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 500, 1000)
p <- c(1e-6, 0.01, 0.1, 0.5, 0.9, 0.99, 1 - 1e-6)

refs <- list()
for (k in seq_along(params)) {
    a <- params[[k]][1]
    b <- params[[k]][2]
    refs[[sprintf("functions_%d", k)]] <- entry(
        "no_data",
        paste0("dbisa(t, scale, shape); pbisa(t, scale, shape, ",
               "lower.tail = TRUE / FALSE); qbisa(p, scale, shape)"),
        list(shape = a, scale = b),
        list(
            t = t, p = p,
            pdf = dbisa(t, scale = b, shape = a),
            cdf = pbisa(t, scale = b, shape = a),
            sf = pbisa(t, scale = b, shape = a, lower.tail = FALSE),
            quantile = qbisa(p, scale = b, shape = a)
        )
    )
}

# lung: c = 0 died, 1 censored (the fixture's SurPyval flag)
x <- lung$time
cc <- lung$c

negll <- function(u) {
    a <- exp(u[1])
    b <- exp(u[2])
    -(sum(dbisa(x[cc == 0], scale = b, shape = a, log = TRUE)) +
      sum(pbisa(x[cc == 1], scale = b, shape = a, lower.tail = FALSE,
                log.p = TRUE)))
}
start <- c(log(sd(log(x))), log(median(x)))
fit <- optim(start, negll, method = "BFGS", hessian = FALSE,
             control = list(reltol = 1e-14, maxit = 10000))
fit <- optim(fit$par, negll, method = "Nelder-Mead", hessian = FALSE,
             control = list(reltol = 1e-15, maxit = 20000))
est <- exp(fit$par)
# the Hessian in the natural parameters (not the log ones searched)
negll_nat <- function(q) negll(log(q))
h <- optimHess(est, negll_nat)
se <- sqrt(diag(solve(h)))

refs[["fit_lung"]] <- entry(
    "lung",
    paste0("optim (BFGS, then Nelder-Mead) on -sum(dbisa(x_fail, log = ",
           "TRUE)) - sum(pbisa(x_cens, lower.tail = FALSE, log.p = TRUE)); ",
           "optimHess in (shape, scale)"),
    list(columns = "time, c", reltol = 1e-15),
    list(loglik = -fit$value, est = est, se = se)
)

out <- list(
    generator = "scripts/reference/reference_r_birnbaum_saunders.R",
    R = R.version.string,
    references = refs
)
writeLines(
    toJSON(out, auto_unbox = TRUE, digits = NA, pretty = TRUE),
    file.path(data_dir, "r_birnbaum_saunders.json")
)
