# Reference results from R msm for misclassified states in the panel-data
# multi-state models (surpyval.multistate.PanelMultiState and
# PanelMultiStateRegression with misclassification=), for
# surpyval/tests/reference/test_multistate_panel_misclassification.py.
#
# Writes surpyval/tests/reference/data/r_multistate_panel_misclassification.json,
# with the software, its version, the call and the settings of each
# entry. Run from the repository root, after
#
#     python scripts/reference/make_fixtures.py
#
# with msm in the library path:
#
#     R_LIBS_USER=<library with msm> \
#         Rscript scripts/reference/reference_r_multistate_panel_misclassification.R
#
# Written with R 4.3.3 and msm 1.7.1. Re-running reproduces the file.
#
# The fixture (fixtures.json, "multistate_panel_misclassified") is 400
# simulated units of a four-state progressive Markov model whose visits
# can record the wrong state, with the transitions (1-2, 1-4, 2-3, 2-4,
# 3-4) and the misclassification structure (1 as 2, 2 as 1, 2 as 3, 3 as
# 2) of msm's cav example, exactly timed deaths (obstype 3), last visits
# that saw only "alive" (state 99, one of 1, 2, 3) and first visits known
# for certain (known = 1, msm's obstrue).
#
# What each reference is (every fit with optim's reltol = 1e-14, so that
# its maximum is reached to the digits compared):
#
# * "given": msm(state ~ time, subject = id, qmatrix = Q, ematrix = E,
#   obstype = obstype, deathexact = 4, censor = 99, censor.states =
#   c(1, 2, 3), obstrue = known, initprobs = c(0.7, 0.2, 0.1, 0)): the
#   log-likelihood, qmatrix.msm (the intensities, their delta-method
#   standard errors and 95% bounds), ematrix.msm (the misclassification
#   probabilities, standard errors and bounds), pmatrix.msm at t = 1 and
#   5, sojourn.msm, and viterbi.msm's fitted path.
# * "other_start": as "given" with initprobs = c(0.6, 0.25, 0.15, 0).
#   msm's own estimate of the initial probabilities (est.initprobs =
#   TRUE) is not a reference: msm 1.7.1 fits it by Nelder-Mead, which
#   stops with the intensities at 1.04 times their starting values (on
#   this fixture, with or without obstrue) and reports a log-likelihood
#   287 above that of the fit at the true probabilities, so it is not
#   the maximum of the likelihood the other fits report. SurPyval's
#   estimate is checked against msm's likelihood at given probabilities
#   instead: it is above both of these.
# * "readings": as "given" without obstrue: every first visit a reading.
# * "held": as "given" with fixedpars = 6: the probability that state 1
#   is recorded as 2 held at 0.05.
# * "covariates": as "given" with covariates = ~ male: the
#   log-likelihood, qmatrix.msm(covariates = 0), hazard.msm and the
#   misclassification probabilities.
#
# msm's cav data are not copied into the repository (their licence is
# unclear, DECISIONS.md 13 Nov 2026); msm's results on them are recorded
# here ("cav", "cav_readings") so that a local check can read them:
# msm(state ~ years, subject = PTNUM, data = cav, qmatrix = Qm, ematrix =
# ematrix, deathexact = 4, obstrue = firstobs), the model of msm's
# manual, and the same without obstrue.
suppressPackageStartupMessages({
  library(msm)
  library(jsonlite)
})

data_dir <- file.path("surpyval", "tests", "reference", "data")
if (!file.exists(file.path(data_dir, "fixtures.json"))) {
  stop("Run from the repository root (fixtures.json not found)")
}
out_file <- file.path(data_dir, "r_multistate_panel_misclassification.json")
fx <- fromJSON(file.path(data_dir, "fixtures.json"))
v_msm <- as.character(packageVersion("msm"))

d <- as.data.frame(fx$multistate_panel_misclassified$columns)
Q <- rbind(
  c(0, 0.15, 0, 0.05),
  c(0, 0, 0.2, 0.05),
  c(0, 0, 0, 0.2),
  c(0, 0, 0, 0)
)
E <- rbind(
  c(0, 0.05, 0, 0),
  c(0.1, 0, 0.1, 0),
  c(0, 0.1, 0, 0),
  c(0, 0, 0, 0)
)
P0 <- c(0.7, 0.2, 0.1, 0)
ctl <- list(reltol = 1e-14, maxit = 10000)

mat <- function(m) unname(lapply(seq_len(nrow(m)), function(i) m[i, ]))
trans_vec <- function(m, S = Q) {
  # the allowed entries, row by row (msm's order)
  out <- c()
  for (i in 1:4) for (j in 1:4) if (S[i, j] > 0) out <- c(out, m[i, j])
  out
}
qvals <- function(fit, cov = NULL) {
  q <- if (is.null(cov)) qmatrix.msm(fit, ci = "delta")
       else qmatrix.msm(fit, covariates = cov, ci = "delta")
  list(q = trans_vec(q$estimates), q_se = trans_vec(q$SE),
       q_lower = trans_vec(q$L), q_upper = trans_vec(q$U))
}
evals <- function(fit) {
  e <- ematrix.msm(fit, ci = "delta")
  list(e = trans_vec(e$estimates, E), e_se = trans_vec(e$SE, E),
       e_lower = trans_vec(e$L, E), e_upper = trans_vec(e$U, E),
       E = mat(unclass(e$estimates)))
}
hvals <- function(fit) {
  h <- hazard.msm(fit)
  out <- list()
  for (nm in names(h)) {
    out[[paste0("hr_", nm)]] <- unname(h[[nm]][, "HR"])
    out[[paste0("hr_lower_", nm)]] <- unname(h[[nm]][, "L"])
    out[[paste0("hr_upper_", nm)]] <- unname(h[[nm]][, "U"])
  }
  out
}

references <- list()
add <- function(id, call, settings, values, fixture) {
  references[[id]] <<- list(
    fixture = fixture,
    software = "R msm",
    version = v_msm,
    call = call,
    settings = settings,
    values = values
  )
}
FX <- "multistate_panel_misclassified"
base_call <- paste("msm(state ~ time, subject = id, data = d, qmatrix = Q,",
                   "ematrix = E, obstype = obstype, deathexact = 4,",
                   "censor = 99, censor.states = c(1, 2, 3)%s, control =",
                   "list(reltol = 1e-14, maxit = 10000))")
settings <- list(
  transitions = "1-2, 1-4, 2-3, 2-4, 3-4 (msm order)",
  misclassification = "1 as 2, 2 as 1, 2 as 3, 3 as 2 (true as recorded)",
  bounds = paste("95%, delta method: log scale for an intensity; for a",
                 "probability, msm's bounds on log(e_ro / e_rr) carried to",
                 "e_ro with the row's other logits at their estimates")
)

fit <- msm(state ~ time, subject = id, data = d, qmatrix = Q, ematrix = E,
           obstype = obstype, deathexact = 4, censor = 99,
           censor.states = c(1, 2, 3), obstrue = known, initprobs = P0,
           control = ctl)
soj <- sojourn.msm(fit)
vit <- viterbi.msm(fit)
vals <- c(list(loglik = as.numeric(logLik(fit))), qvals(fit), evals(fit),
          list(times = c(1, 5),
               P1 = mat(unclass(pmatrix.msm(fit, t = 1))),
               P5 = mat(unclass(pmatrix.msm(fit, t = 5))),
               sojourn = unname(soj$estimates), sojourn_se = unname(soj$SE),
               sojourn_lower = unname(soj$L), sojourn_upper = unname(soj$U),
               viterbi = as.integer(vit$fitted)))
add("given",
    sprintf(base_call, ", obstrue = known, initprobs = c(0.7, 0.2, 0.1, 0)"),
    c(settings, list(viterbi = "viterbi.msm(fit)$fitted, in the data's order")),
    vals, FX)

P1 <- c(0.6, 0.25, 0.15, 0)
fit <- msm(state ~ time, subject = id, data = d, qmatrix = Q, ematrix = E,
           obstype = obstype, deathexact = 4, censor = 99,
           censor.states = c(1, 2, 3), obstrue = known, initprobs = P1,
           control = ctl)
vals <- c(list(loglik = as.numeric(logLik(fit))), qvals(fit), evals(fit))
add("other_start",
    sprintf(base_call, ", obstrue = known, initprobs = c(0.6, 0.25, 0.15, 0)"),
    settings, vals, FX)

fit <- msm(state ~ time, subject = id, data = d, qmatrix = Q, ematrix = E,
           obstype = obstype, deathexact = 4, censor = 99,
           censor.states = c(1, 2, 3), initprobs = P0, control = ctl)
vals <- c(list(loglik = as.numeric(logLik(fit))), qvals(fit), evals(fit))
add("readings", sprintf(base_call, ", initprobs = c(0.7, 0.2, 0.1, 0)"),
    c(settings, list(rows = "every first visit a reading (no obstrue)")),
    vals, FX)

fit <- msm(state ~ time, subject = id, data = d, qmatrix = Q, ematrix = E,
           obstype = obstype, deathexact = 4, censor = 99,
           censor.states = c(1, 2, 3), obstrue = known, initprobs = P0,
           fixedpars = 6, control = ctl)
vals <- c(list(loglik = as.numeric(logLik(fit))), qvals(fit),
          list(E = mat(unclass(ematrix.msm(fit, ci = "none")))))
add("held",
    sprintf(base_call, paste(", obstrue = known, initprobs = c(0.7, 0.2,",
                             "0.1, 0), fixedpars = 6")),
    c(settings, list(held = "1 recorded as 2 at 0.05 (the sixth parameter)")),
    vals, FX)

fit <- msm(state ~ time, subject = id, data = d, qmatrix = Q, ematrix = E,
           obstype = obstype, deathexact = 4, censor = 99,
           censor.states = c(1, 2, 3), obstrue = known, initprobs = P0,
           covariates = ~ male, control = ctl)
vals <- c(list(loglik = as.numeric(logLik(fit))),
          qvals(fit, cov = list(male = 0)), hvals(fit), evals(fit))
add("covariates",
    sprintf(base_call, paste(", obstrue = known, initprobs = c(0.7, 0.2,",
                             "0.1, 0), covariates = ~ male")),
    c(settings, list(baseline = "qmatrix.msm(covariates = 0)")),
    vals, FX)

# msm's own cav data (not in the repository): the model of msm's manual
Qm <- rbind(c(0, 0.148, 0, 0.0171), c(0, 0, 0.202, 0.081),
            c(0, 0, 0, 0.126), c(0, 0, 0, 0))
Em <- rbind(c(0, 0.1, 0, 0), c(0.1, 0, 0.1, 0), c(0, 0.1, 0, 0),
            c(0, 0, 0, 0))
cav_call <- paste("msm(state ~ years, subject = PTNUM, data = cav, qmatrix",
                  "= Qm, ematrix = ematrix, deathexact = 4%s, control =",
                  "list(reltol = 1e-14, maxit = 10000))")
cav_settings <- c(settings, list(
  data = paste("msm::cav (not in the repository): export it with",
               "write.csv(msm::cav, 'cav.csv', row.names = FALSE) and set",
               "SURPYVAL_MSM_CAV to the file")))
fit <- msm(state ~ years, subject = PTNUM, data = cav, qmatrix = Qm,
           ematrix = Em, deathexact = 4, obstrue = firstobs, control = ctl)
vals <- c(list(loglik = as.numeric(logLik(fit))), qvals(fit), evals(fit),
          list(viterbi = as.integer(viterbi.msm(fit)$fitted)))
add("cav", sprintf(cav_call, ", obstrue = firstobs"), cav_settings, vals,
    "msm_cav")
fit <- msm(state ~ years, subject = PTNUM, data = cav, qmatrix = Qm,
           ematrix = Em, deathexact = 4, control = ctl)
vals <- c(list(loglik = as.numeric(logLik(fit))), qvals(fit), evals(fit))
add("cav_readings", sprintf(cav_call, ""), cav_settings, vals, "msm_cav")

out <- list(
  generator = "scripts/reference/reference_r_multistate_panel_misclassification.R",
  R = R.version.string,
  references = references
)
writeLines(
  toJSON(out, digits = NA, auto_unbox = TRUE, na = "null", pretty = TRUE),
  out_file
)
