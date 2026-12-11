# Reference values for the bootstrap of the Aalen-Johansen estimates
# (CompetingRisks.cb and MultiState.cb with method='bootstrap'), printed
# for surpyval/tests/reference/test_aj_bootstrap.py.
#
#     Rscript scripts/reference/reference_r_aj_bootstrap.R
#
# Written with R 4.x and survival 3.x (the versions are printed).
#
# A bootstrap's draws cannot be matched to R's (boot draws with R's own
# random numbers), so what is checked is the ideal bootstrap (Efron and
# Tibshirani 1993, section 6.2): every one of the K^K ordered resamples of
# the K units, each of probability 1 / K^K, refitted by R's own
# Aalen-Johansen estimate (survfit of multi-state data). Each statistic is
# the estimate at one time t, missing where t is past the resample's last
# time and the estimate is not settled there (a unit seen then was
# censored, or moved into a state it could leave): it is not estimated.
# Printed for each: the
# number of resamples with it missing, and the mean and variance (divisor
# the number not missing) of the rest.
#
# "cr": five units, causes a and b, the second and the last censored
# (one row each); the cumulative incidence of a at 3.5 and at 4.5.
# "ms": four units of an illness-death model, a unit's spells resampled
# together; the probability of being ill at 5 and 7.5 and dead at 6.5.
suppressPackageStartupMessages(library(survival))
cat("R ", R.version$major, ".", R.version$minor, " survival ",
    as.character(packageVersion("survival")), "\n", sep = "")

report <- function(label, values) {
  ok <- !is.na(values)
  v <- values[ok]
  cat(sprintf("%s missing=%d mean=%.17g var=%.17g\n", label,
              sum(!ok), mean(v), mean((v - mean(v))^2)))
}

resamples <- function(k) {
  as.matrix(expand.grid(rep(list(seq_len(k)), k)))
}

# -- competing risks ---------------------------------------------------------
x <- c(1, 2, 3, 4, 5)
e <- c(1, 0, 2, 1, 0)  # 0 censored, 1 = cause a, 2 = cause b
cif_a <- function(rows, t) {
  last <- x[rows] == max(x[rows])
  if (t > max(x[rows]) && any(e[rows][last] == 0)) return(NA)
  fit <- survfit(Surv(x[rows], factor(e[rows], 0:2)) ~ 1)
  s <- summary(fit, times = t, extend = TRUE)
  # pstate columns: (s0), 1, 2
  s$pstate[1, which(fit$states == "1")]
}
draws <- resamples(length(x))
for (t in c(3.5, 4.5)) {
  values <- apply(draws, 1, function(r) cif_a(r, t))
  report(sprintf("cr cif_a(%g)", t), values)
}

# -- multi-state ---------------------------------------------------------------
# Unit, entry, exit, from, to ("" censored).
spells <- data.frame(
  id = c(1, 1, 2, 2, 3, 4),
  start = c(0, 2, 0, 3, 0, 0),
  stop = c(2, 6, 3, 8, 4, 7),
  from = c("healthy", "ill", "healthy", "ill", "healthy", "healthy"),
  to = c("ill", "dead", "ill", "", "dead", "")
)
states <- c("healthy", "ill", "dead")
occupancy <- function(units, t, state) {
  rows <- do.call(rbind, lapply(seq_along(units), function(j) {
    s <- spells[spells$id == units[j], ]
    s$id <- j  # each drawn copy a unit of its own
    s
  }))
  last <- rows$stop == max(rows$stop)
  if (t > max(rows$stop) && any(rows$to[last] != "dead")) return(NA)
  # No transition at all (survfit refuses it): everyone stays healthy.
  if (all(rows$to == "")) return(as.numeric(state == "healthy"))
  rows$status <- factor(ifelse(rows$to == "", "censor", rows$to),
                        c("censor", states))
  rows$from <- factor(rows$from, states)
  fit <- survfit(Surv(start, stop, status) ~ 1, data = rows, id = id,
                 istate = from)
  s <- summary(fit, times = t, extend = TRUE)
  p <- s$pstate[1, ]
  names(p) <- fit$states
  if (state %in% names(p)) p[[state]] else 0
}
units <- resamples(4)
for (q in list(list(5, "ill"), list(6.5, "dead"), list(7.5, "ill"))) {
  values <- apply(units, 1, function(u) occupancy(u, q[[1]], q[[2]]))
  report(sprintf("ms %s(%g)", q[[2]], q[[1]]), values)
}
