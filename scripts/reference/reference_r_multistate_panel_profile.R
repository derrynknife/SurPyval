# Profile-likelihood bounds from R msm for the panel-data multi-state
# models (surpyval.multistate.PanelMultiState and
# PanelMultiStateRegression), for
# surpyval/tests/multistate/test_panel_bounds.py.
#
# Writes surpyval/tests/reference/data/r_multistate_panel_profile.json.
# Run from the repository root, after
#
#     python scripts/reference/make_fixtures.py
#
# with msm in the library path:
#
#     Rscript scripts/reference/reference_r_multistate_panel_profile.R
#
# Written with R 4.3.3 and msm 1.7.1. Re-running reproduces the file.
#
# msm offers no profile-likelihood interval, but it fits with parameters
# held at given values (fixedpars). The 95% profile-likelihood bound on
# a parameter (Cox & Hinkley 1974 section 9.3; Meeker & Escobar 1998
# section 8.3) is each value at which msm's maximised log-likelihood,
# with that parameter held there, is qchisq(0.95, 1) / 2 below the
# maximum. Each end is found by uniroot (tol 1e-10) on that difference,
# each held fit started from the estimate (started from the crude
# qmatrix, msm's optimiser can stop short of the held maximum, which moved
# an end by 0.6%), and checked: the deviance there is the critical value
# to 1e-6. Every fit uses optim's reltol = 1e-14, on the fixture
# "multistate_panel" (see reference_r_multistate_panel.R):
#
# * "panel": the seven intensities of the fit without covariates,
#   searched on the log of the intensity;
# * "covariates": the coefficient of male (the log intensity ratio) on
#   the moves 1-2 and 2-4 in the fit with covariates = ~ male, on its own
#   scale (it does not depend on msm's centring of the covariates).
suppressPackageStartupMessages({
  library(msm)
  library(jsonlite)
})

data_dir <- file.path("surpyval", "tests", "reference", "data")
if (!file.exists(file.path(data_dir, "fixtures.json"))) {
  stop("Run from the repository root (fixtures.json not found)")
}
out_file <- file.path(data_dir, "r_multistate_panel_profile.json")
fx <- fromJSON(file.path(data_dir, "fixtures.json"))
v_msm <- as.character(packageVersion("msm"))

d <- as.data.frame(fx$multistate_panel$columns)
Q <- rbind(
  c(0, 0.25, 0, 0.25),
  c(0.166, 0, 0.166, 0.166),
  c(0, 0.25, 0, 0.25),
  c(0, 0, 0, 0)
)
ctl <- list(reltol = 1e-14, maxit = 10000)
crit <- qchisq(0.95, 1) / 2
allowed <- which(t(Q) > 0)  # msm's order: row by row

fit_q <- function(q, fixed = NULL, cov = NULL, covinits = NULL) {
  args <- list(formula = state ~ time, subject = quote(id), data = d,
               qmatrix = q, obstype = quote(obstype), deathexact = 4,
               censor = 99, censor.states = c(1, 2, 3), control = ctl)
  if (!is.null(fixed)) args$fixedpars <- fixed
  if (!is.null(cov)) {
    # (uncentred, so that the initial intensities are those at Z = 0)
    args$covariates <- cov
    args$covinits <- covinits
    args$center <- FALSE
  }
  do.call(msm, args)
}

ends <- function(f, est, se) {
  # each end of {v: f(v) <= 0}, bracketed by the estimate and 4 standard
  # errors (delta method) on either side; a value at which msm's
  # likelihood overflows is outside the interval
  g <- function(v) tryCatch(f(v), error = function(e) 1e6)
  out <- c(uniroot(g, c(est - 4 * se, est), tol = 1e-10)$root,
           uniroot(g, c(est, est + 4 * se), tol = 1e-10)$root)
  # each end checked: the held fit's deviance there is the critical value
  for (v in out) {
    if (abs(f(v)) > 1e-6) stop(sprintf("deviance off by %g at %g", f(v), v))
  }
  out
}

# -- the intensities ------------------------------------------------------
fit <- fit_q(Q)
ll <- as.numeric(logLik(fit))
qm <- qmatrix.msm(fit, ci = "delta")
qhat <- t(qm$estimates)[allowed]
qse <- t(qm$SE)[allowed] / qhat  # (of the log)
lower <- upper <- numeric(length(qhat))
for (k in seq_along(qhat)) {
  f <- function(logq) {
    # (msm holds the k-th intensity at its initial value)
    q <- t(qmatrix.msm(fit, ci = "none"))
    q[allowed[k]] <- exp(logq)
    ll - as.numeric(logLik(fit_q(t(q), fixed = k))) - crit
  }
  e <- exp(ends(f, log(qhat[k]), qse[k]))
  lower[k] <- e[1]
  upper[k] <- e[2]
}
panel <- list(loglik = ll, q = qhat, q_lower = lower, q_upper = upper)

# -- the coefficient of male ----------------------------------------------
fit <- fit_q(Q, cov = ~ male, covinits = list(male = rep(0, 7)))
ll <- as.numeric(logLik(fit))
q0 <- qmatrix.msm(fit, covariates = 0, ci = "none")
beta <- t(fit$Qmatrices$male)[allowed]
bse <- sqrt(diag(fit$covmat))[length(allowed) + seq_along(allowed)]
which_moves <- c(1, 5)  # 1-2 and 2-4, in msm's order
b_lower <- b_upper <- numeric(length(which_moves))
for (j in seq_along(which_moves)) {
  k <- which_moves[j]
  f <- function(b) {
    inits <- beta
    inits[k] <- b
    # (every held fit starts from the estimate)
    held <- fit_q(q0, fixed = length(allowed) + k, cov = ~ male,
                  covinits = list(male = inits))
    ll - as.numeric(logLik(held)) - crit
  }
  e <- ends(f, beta[k], bse[k])
  b_lower[j] <- e[1]
  b_upper[j] <- e[2]
}
covariates <- list(loglik = ll, moves = which_moves, male = beta[which_moves],
                   male_lower = b_lower, male_upper = b_upper)

ref <- function(call, settings, values) {
  list(fixture = "multistate_panel", software = "R msm", version = v_msm,
       call = call, settings = settings, values = values)
}
base <- paste("msm(state ~ time, subject = id, data = d, qmatrix = Q,",
              "obstype = obstype, deathexact = 4, censor = 99,",
              "censor.states = c(1, 2, 3)%s, control = list(reltol =",
              "1e-14, maxit = 10000))")
out <- list(
  generator = "scripts/reference/reference_r_multistate_panel_profile.R",
  R = R.version.string,
  references = list(
    panel = ref(sprintf(base, ""), list(
      transitions = "1-2, 1-4, 2-1, 2-3, 2-4, 3-2, 3-4 (msm order)",
      bounds = paste("95% profile likelihood: the intensity held",
                     "(fixedpars) where 2 (loglik - held loglik) =",
                     "qchisq(0.95, 1), uniroot tol 1e-10 on its log")),
      panel),
    covariates = ref(sprintf(base, paste(", covariates = ~ male, covinits =",
                                           "list(male = rep(0, 7)), center = FALSE")), list(
      moves = "1-2 and 2-4 (positions 1 and 5 in msm order)",
      bounds = paste("95% profile likelihood: the coefficient of male",
                     "held (fixedpars, covinits) where 2 (loglik - held",
                     "loglik) = qchisq(0.95, 1), uniroot tol 1e-10")),
      covariates)
  )
)
writeLines(
  toJSON(out, digits = NA, auto_unbox = TRUE, na = "null", pretty = TRUE),
  out_file
)
