# Reference results from R for the promotion-time (non-mixture, bounded
# cumulative hazard) cure regression, surpyval.PromotionTimeCure.
#
# Writes surpyval/tests/reference/data/promotion_time_cure_r.json, which
# surpyval/tests/univariate/regression/test_promotion_time_cure.py
# (test_against_flexsurvcure) reads. For each fit: the software, its
# version, the call, the estimates on the link scale with their standard
# errors, the log-likelihood, the survival at fixed times and the cure
# fraction for two covariate rows, the Wald bounds on the cure fraction at
# those rows; and the data, stored whole.
#
#     Rscript scripts/reference/reference_r_promotion_time_cure.R
#
# Run from the repository root. Needs flexsurv, flexsurvcure and jsonlite
# (first run with R 4.3.3, flexsurvcure 1.3.3).
#
# The model. flexsurvcure's non-mixture model is S(t) = theta^F0(t), theta
# the cured fraction (pnmixsurv), and link = "loglog" is
# theta = exp(-exp(eta)) (flexsurvcure's inv.transforms), so
# S(t) = exp(-exp(eta) F0(t)): SurPyval's promotion-time model with
# log(theta_surpyval) = eta, covariates entering eta (flexsurv's location
# parameter) with the same coefficients and sign. F0's parameters are on
# flexsurv's scales (log shape, log scale; meanlog, log sdlog).
#
# Convergence. flexsurv's default optim (BFGS, reltol about 1.5e-8) stops
# some 2e-6 short of the maximum of the log-likelihood here, which moves
# the coefficients by about 2e-4; the fits are run to reltol = 1e-14, at
# which R's log-likelihood equals SurPyval's to 1e-9.
#
# The cure fraction at a row is summary(type = "link"); its Wald bounds
# are exp(-exp(eta +- 1.96 se)), eta = theta + b'z and se from vcov(fit)
# (the delta method on the link scale, as SurPyval's
# param_cb("theta", Z=...)). summary()'s own intervals are simulated and
# are not used.
#
# The data: 500 units with a binary z1 and a normal z2 (seed 20261127).
# Each carries a Poisson number of latent causes, mean
# 0.6 exp(0.7 z1 - 0.4 z2), each with a Weibull(shape 1.6, scale 12)
# promotion time; the unit fails at the first, and never if it has
# none. Follow-up ends at a uniform(30, 60) time, far past the lives, so
# the cured fraction shows as a plateau.
#
# * weibull: dist = "weibull", theta ~ z1 + z2.
# * lnorm: dist = "lnorm", theta ~ z1 + z2.
# * llogis: dist = "llogis", theta ~ z1 + z2.
# * weibull_scale: dist = "weibull", theta ~ z1 + z2 and the scale on
#   z1 (anc = list(scale = ~ z1)).

suppressPackageStartupMessages({
    library(survival)
    library(flexsurv)
    library(flexsurvcure)
    library(jsonlite)
})

out_path <- file.path("surpyval", "tests", "reference", "data",
                      "promotion_time_cure_r.json")
if (!dir.exists(dirname(out_path))) stop("Run from the repository root")

set.seed(20261127)
n <- 500
z1 <- rbinom(n, 1, 0.5)
z2 <- round(rnorm(n), 4)
causes <- rpois(n, 0.6 * exp(0.7 * z1 - 0.4 * z2))
life <- vapply(causes, function(k) {
    if (k == 0) Inf else min(rweibull(k, shape = 1.6, scale = 12))
}, 0.0)
end <- round(runif(n, 30, 60), 3)
time <- round(pmin(life, end), 4)
status <- as.integer(life <= end)
d <- data.frame(time, status, z1, z2)

rows <- data.frame(z1 = c(0, 1), z2 = c(0, 0.5))
times <- c(2, 5, 10, 20, 40)

fit_one <- function(dist, anc = NULL) {
    args <- list(Surv(time, status) ~ z1 + z2, data = d, dist = dist,
                 link = "loglog", mixture = FALSE,
                 control = list(reltol = 1e-14, maxit = 10000))
    if (!is.null(anc)) args$anc <- anc
    fit <- do.call(flexsurvcure, args)
    sm <- summary(fit, newdata = rows, t = times, type = "survival",
                  ci = FALSE, tidy = TRUE)
    cure <- summary(fit, newdata = rows, type = "link", ci = FALSE,
                    tidy = TRUE)$est
    V <- vcov(fit)[c("theta", "z1", "z2"), c("theta", "z1", "z2")]
    X <- cbind(1, as.matrix(rows))
    eta <- drop(X %*% fit$res.t[c("theta", "z1", "z2"), "est"])
    se_eta <- sqrt(rowSums((X %*% V) * X))
    q <- qnorm(0.975)
    list(
        software = "R flexsurvcure",
        version = as.character(packageVersion("flexsurvcure")),
        call = paste0("flexsurvcure(Surv(time, status) ~ z1 + z2, dist = '",
                      dist, "', link = 'loglog', mixture = FALSE",
                      if (!is.null(anc)) ", anc = list(scale = ~ z1)" else "",
                      ", control = list(reltol = 1e-14, maxit = 10000))"),
        names = rownames(fit$res.t),
        estimate = unname(fit$res.t[, "est"]),
        se = unname(fit$res.t[, "se"]),
        loglik = fit$loglik,
        times = times,
        rows = rows,
        sf = sm$est,
        convergence = fit$opt$convergence,
        cure = cure,
        cure_lower = exp(-exp(eta + q * se_eta)),
        cure_upper = exp(-exp(eta - q * se_eta))
    )
}

refs <- list(
    weibull = fit_one("weibull"),
    lnorm = fit_one("lnorm"),
    llogis = fit_one("llogis"),
    weibull_scale = fit_one("weibull", anc = list(scale = ~ z1))
)

out <- list(
    generator = "scripts/reference/reference_r_promotion_time_cure.R",
    r_version = paste(R.version$major, R.version$minor, sep = "."),
    data = as.list(d),
    references = refs
)
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, pretty = TRUE),
           out_path)
cat("wrote", out_path, "\n")
