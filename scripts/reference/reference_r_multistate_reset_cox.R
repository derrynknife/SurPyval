# Reference results from R for the Cox model per transition on the reset
# clock (surpyval.multistate.MultiStateProportionalHazards with
# clock = "reset"), for
# surpyval/tests/reference/test_multistate_reset_cox.py.
#
# Writes surpyval/tests/reference/data/r_multistate_reset_cox.json. Run
# from the repository root, after
#
#     python scripts/reference/make_fixtures.py
#
# with mstate in the library path:
#
#     R_LIBS_USER=<library with mstate> \
#         Rscript scripts/reference/reference_r_multistate_reset_cox.R
#
# Re-running reproduces the file byte for byte (mssample is seeded).
#
# The fixtures (fixtures.json) are those of reference_r_multistate.R:
# "mgus2_multistate" (MGUS -> pcm -> death, MGUS -> death; no way back)
# and "multistate" (a simulated illness-death model with recovery, so a
# way back: healthy -> ill -> healthy).
#
# What each reference is:
#
# * coxph(Surv(time, status) ~ <covariates by transition> +
#   strata(trans)) on the stacked spells with time = Tstop - Tstart, the
#   time spent in the state (mstate's "clock reset"): the coefficients,
#   their standard errors and the log partial likelihood.
# * msfit(newdata, trans): each transition's predicted cumulative hazard
#   for one covariate profile, at a grid of times in the state.
# * exact: for the model with no way back, the state occupation
#   probabilities from MGUS written out here from msfit's hazards (the
#   sum over the times pcm is entered at; mstate has no function for it).
#   It is the same sum as SurPyval's, in R's arithmetic on R's hazards:
#   a check of the hazards and the bookkeeping, not an independent
#   method (mssample below is that). It does not apply the rule for
#   hazards that add up to more than 1, and is compared before the
#   first such time.
# * mssample(Haz, trans, clock = "reset", M = 50000): the state
#   occupation probabilities by simulating paths, mstate's own way; its
#   Monte Carlo standard error is at most 0.0023. At "sim_times", the
#   times before "cut" (see the code).
suppressPackageStartupMessages({
  library(survival)
  library(mstate)
  library(jsonlite)
})

data_dir <- file.path("surpyval", "tests", "reference", "data")
if (!file.exists(file.path(data_dir, "fixtures.json"))) {
  stop("Run from the repository root (fixtures.json not found)")
}
out_file <- file.path(data_dir, "r_multistate_reset_cox.json")
fx <- fromJSON(file.path(data_dir, "fixtures.json"))
v_survival <- as.character(packageVersion("survival"))
v_mstate <- as.character(packageVersion("mstate"))
M <- 50000

spells <- function(name, states) {
  d <- as.data.frame(lapply(fx[[name]]$columns, function(v) {
    if (is.list(v)) sapply(v, function(u) if (is.null(u)) NA else u) else v
  }))
  d$state <- states[d$state]
  d$e <- ifelse(is.na(d$e), NA, states[d$e])
  d
}

stack <- function(long, tmat, covs = character()) {
  tr <- to.trans2(tmat)
  rows <- list()
  for (k in seq_len(nrow(long))) {
    from <- match(long$state[k], colnames(tmat))
    for (h in tr$transno[tr$from == from]) {
      to <- tr$to[tr$transno == h]
      row <- data.frame(id = long$id[k], from = from, to = to, trans = h,
                        Tstart = long$tl[k], Tstop = long$x[k],
                        status = as.numeric(!is.na(long$e[k]) &&
                                            long$e[k] == colnames(tmat)[to]))
      for (cv in covs) row[[cv]] <- long[[cv]][k]
      rows[[length(rows) + 1]] <- row
    }
  }
  st <- do.call(rbind, rows)
  # Stays of one recorded length must be equal to tie: 31 - 30.9 and
  # 0.1 differ in their last digits. coxph's timefix ties them for the
  # coefficients, but msfit's baseline hazards do not (the MGUS
  # fixture's nine deaths 0.1 months after progression were given
  # sequential increments, a pcm -> death hazard 0.0017 higher under
  # Breslow's ties). SurPyval ties lengths within a relative tolerance
  # of one another before fitting, as timefix does; rounding here to
  # six places ties the same lengths of these fixtures.
  st$time <- round(st$Tstop - st$Tstart, 6)
  attr(st, "trans") <- tmat
  class(st) <- c("msdata", "data.frame")
  st
}

nums <- function(v) unname(as.numeric(v))

# A right-continuous step function of the grid, 0 before it starts.
step <- function(times, grid, values) {
  idx <- findInterval(times, grid)
  c(0, values)[idx + 1]
}

references <- list()
add <- function(id, fixture, call, settings, values) {
  references[[id]] <<- list(
    fixture = fixture, software = "mstate",
    version = sprintf("survival %s, mstate %s", v_survival, v_mstate),
    call = call, settings = settings, values = values
  )
}

reset_case <- function(id, fixture, long, tmat, states, cov, profile, ties,
                       durations, times, exact) {
  K <- max(tmat, na.rm = TRUE)
  st <- stack(long, tmat, cov)
  cols <- paste0(cov, ".", seq_len(K))
  for (h in seq_len(K)) st[[cols[h]]] <- ifelse(st$trans == h, st[[cov]], 0)
  f <- as.formula(paste("Surv(time, status) ~", paste(cols, collapse = " + "),
                        "+ strata(trans)"))
  cx <- coxph(f, data = st, method = ties)
  newdata <- data.frame(trans = seq_len(K), strata = seq_len(K))
  for (h in seq_len(K)) newdata[[cols[h]]] <- ifelse(newdata$trans == h,
                                                     profile, 0)
  msf <- msfit(cx, newdata = newdata, trans = tmat)
  vals <- list(
    coef = nums(coef(cx)), coef_names = names(coef(cx)),
    se_coef = nums(sqrt(diag(vcov(cx)))), loglik = nums(cx$loglik[2]),
    profile = profile, durations = durations, times = times
  )
  tr <- to.trans2(tmat)
  for (h in seq_len(K)) {
    hz <- msf$Haz[msf$Haz$trans == h, ]
    key <- paste0("Haz_", states[tr$from[h]], "_", states[tr$to[h]])
    vals[[key]] <- step(durations, hz$time, hz$Haz)
  }
  if (exact) {
    # No way back: from state 1, a unit is in state 2 at t if it moved
    # there at some u <= t and has stayed t - u.
    hz <- lapply(seq_len(K), function(h) msf$Haz[msf$Haz$trans == h, ])
    u <- hz[[1]]$time
    d1 <- diff(c(0, hz[[1]]$Haz))
    d2 <- diff(c(0, hz[[2]]$Haz))
    d3 <- diff(c(0, hz[[3]]$Haz))
    s1 <- cumprod(1 - d1 - d2)
    before <- c(1, s1[-length(s1)])
    s2 <- function(v) sapply(v, function(w) prod(1 - d3[u <= w]))
    p1 <- step(times, u, s1)
    p1[times < u[1]] <- 1
    p2 <- sapply(times, function(t) {
      on <- u <= t & d1 > 0
      sum(before[on] * d1[on] * s2(t - u[on]))
    })
    vals$exact <- list(p1, p2, 1 - p1 - p2)
    names(vals$exact) <- states
  }
  # Late on, where one unit is left in a state, the predicted hazards of
  # leaving it can add up to more than 1, which mssample cannot sample
  # from. A probability at t depends only on the hazards at times in a
  # state of t or less, so the hazards are cut off before the first such
  # time (they stay flat after it) and only earlier times are simulated.
  cut <- Inf
  for (from in unique(tr$from)) {
    hs <- tr$transno[tr$from == from]
    grid <- sort(unique(msf$Haz$time))
    total <- rowSums(sapply(hs, function(h) {
      hz <- msf$Haz[msf$Haz$trans == h, ]
      diff(c(0, step(grid, hz$time, hz$Haz)))
    }))
    if (any(total >= 1)) cut <- min(cut, grid[which(total >= 1)[1]])
  }
  haz <- msf$Haz[msf$Haz$time < cut, ]
  sim_times <- times[times < cut]
  stopifnot(length(sim_times) >= 2)
  vals$cut <- if (is.finite(cut)) cut else NULL
  vals$sim_times <- sim_times
  set.seed(20261207)
  sim <- mssample(haz, tmat, clock = "reset", output = "state",
                  tvec = sim_times, M = M)
  vals$mssample <- lapply(seq_along(states),
                          function(j) nums(sim[[paste0("pstate", j)]]))
  names(vals$mssample) <- states
  vals$M <- M
  add(id, fixture,
      sprintf(paste0("coxph(%s, method = '%s') with time = Tstop - Tstart; ",
                     "msfit(newdata, trans); mssample(Haz, trans, clock = ",
                     "'reset', output = 'state', tvec, M = %d)"),
              deparse(f, width.cutoff = 500L), ties, M),
      list(ties = ties, covariate = cov, profile = profile,
           start = paste("just entered", states[1]), seed = 20261207),
      vals)
}

mgus_states <- c("mgus", "pcm", "death")
sim_states <- c("healthy", "ill", "dead")
mgus_long <- spells("mgus2_multistate", mgus_states)
sim_long <- spells("multistate", sim_states)
sim_long$zb <- as.numeric(sim_long$id %% 3 == 0)
mgus_tmat <- transMat(list(c(2, 3), c(3), c()), names = mgus_states)
sim_tmat <- transMat(list(c(2, 3), c(1, 3), c()), names = sim_states)

for (ties in c("efron", "breslow")) {
  reset_case(paste0("reset_cox_mgus2_", ties), "mgus2_multistate", mgus_long,
             mgus_tmat, mgus_states, "male", 1, ties,
             c(1, 12, 60, 120, 240, 400), c(12, 60, 120, 240, 360), TRUE)
}
reset_case("reset_cox_sim_efron", "multistate", sim_long, sim_tmat,
           sim_states, "zb", 1, "efron", c(0.5, 1, 2, 4, 8),
           c(1, 2, 4, 8), FALSE)

out <- list(
  generator = "scripts/reference/reference_r_multistate_reset_cox.R",
  R = R.version.string,
  references = references
)
writeLines(
  toJSON(out, digits = NA, auto_unbox = TRUE, na = "null", pretty = TRUE),
  out_file
)
