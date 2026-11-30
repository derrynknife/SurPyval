# Reference values for the chance of each failure mode of a running item
# under a joint model (surpyval's JointModel.predict(...).cif(x, mode)),
# printed for surpyval/tests/reference/test_joint_cif.py.
#
#     R_LIBS_USER=<library with JM> Rscript scripts/reference/reference_r_jm_cif.R
#
# Written with R 4.3.3, JM 1.5.2, nlme and survival (the versions are
# printed). Takes about six minutes.
#
# The Mayo PBC trial (surpyval/datasets/pbc2.csv; the pbc2 of JM): the
# marker is log serum bilirubin, a straight line in years since enrolment
# with a level and a rate of each patient's own; the two failure modes are
# death and transplant (alive: censored). JM fits competing risks only with
# method = "spline-PH-GH" on the data stacked by crLong: each mode's hazard
#
#     h_k(t | b) = exp(B_k(t) gamma_k + alpha_k m(t | b)),
#
# B_k a cubic B-spline basis in t (JM's knots, the same for both modes),
# m the patient's line; interFact = ~ CR gives each mode its own alpha.
# SurPyval's baseline is a Weibull for each mode, so the two models differ
# in the baseline (by definition) and the comparison is loose.
#
# JM's control is tightened before comparing: the pseudo-adaptive
# Gauss-Hermite rule of the "aGH" methods (typeGH = "adaptive"; the
# "spline-PH-GH" method's default is a rule not centred on each patient,
# which on these data moves the noise sd from 0.347 to 0.383), 15 points a
# dimension, 15-point Gauss-Kronrod, and the EM and quasi-Newton searches
# run to tolerances of 1e-9 (tol1, tol2) and 1e-12 (tol3).
#
# survfitJM() refuses competing-risks fits ("not currently implemented"),
# so the cumulative incidences are worked out here from JM's estimates, as
# survfitJM's first-order estimate does for one mode: for a patient alive
# at u with readings up to u, over its line's parameters b given the
# readings and survival to u,
#
#     CIF_k(x) = E[ int_u^x h_k(s | b) S(s | b) / S(u | b) ds ],
#
# S(s | b) = exp(-sum_k int_0^s h_k), the integral over b by a 30-point
# Gauss-Hermite rule a dimension centred at the mode of b's density with
# its curvature, and the integrals in time by 20-point Gauss-Legendre on
# each piece between JM's knots. To check that this reads JM's model as
# JM does, the same code works out the marginal log-likelihood at JM's
# estimates, which is printed beside JM's own. The same code then works
# out the incidences of SurPyval's model (Weibull baselines) at
# SurPyval's estimates, typed in below: the matching specification, which
# checks SurPyval's working of the incidence to its quadrature's error.
suppressPackageStartupMessages({
  library(JM)
  library(statmod)
})
cat("R ", R.version$major, ".", R.version$minor,
    " JM ", as.character(packageVersion("JM")),
    " nlme ", as.character(packageVersion("nlme")),
    " survival ", as.character(packageVersion("survival")), "\n", sep = "")

pbc <- read.csv("surpyval/datasets/pbc2.csv", check.names = FALSE)
pbc$y <- log(pbc$serBilir)
pbc.id <- pbc[!duplicated(pbc$id), ]
pbc.cr <- crLong(pbc.id, statusVar = "status", censLevel = "alive",
                 nameStrata = "CR")

lmeFit <- lme(y ~ year, random = ~ year | id, data = pbc,
              control = lmeControl(opt = "optim"))
coxFit <- coxph(Surv(years, status2) ~ strata(CR), data = pbc.cr, x = TRUE)
control <- list(typeGH = "adaptive", GHk = 15, GKk = 15, iter.EM = 200,
                iter.qN = 1000, tol1 = 1e-9, tol2 = 1e-9, tol3 = 1e-12,
                numeriDeriv = "cd", eps.Hes = 1e-5)
fit <- jointModel(lmeFit, coxFit, timeVar = "year", method = "spline-PH-GH",
                  CompRisk = TRUE, interFact = list(value = ~ CR, data = pbc.cr),
                  control = control)

co <- fit$coefficients
D <- co$D
modes <- levels(fit$y$strata)  # "dead", "transplanted"
alpha <- c(co$alpha[[1]], co$alpha[[1]] + co$alpha[[2]])
names(alpha) <- modes
knots <- fit$control$knots
nb <- length(co$gammas.bs) / length(modes)
gam <- lapply(seq_along(modes), function(k) co$gammas.bs[(k - 1) * nb + 1:nb])

cat("fit:\n")
out <- c(a = co$betas[[1]], b = co$betas[[2]],
         sd_a = sqrt(D[1, 1]), sd_b = sqrt(D[2, 2]),
         corr_a_b = D[1, 2] / sqrt(D[1, 1] * D[2, 2]),
         sd_noise = co$sigma)
for (n in names(out)) cat(sprintf("  %s = %.10g\n", n, out[[n]]))
for (k in modes) cat(sprintf("  %s: marker_effect = %.10g\n", k, alpha[[k]]))
cat(sprintf("  logLik = %.8f\n", as.numeric(logLik(fit))))
V <- vcov(fit)
se <- sqrt(diag(V))
for (k in match(c("Y.(Intercept)", "Y.year"), names(se))) {
  cat(sprintf("  se[%s] = %.6g\n", names(se)[k], se[k]))
}
ia <- match(c("T.", "T.CRtransplanted"), names(se))
cat(sprintf("  se[dead: marker_effect] = %.6g\n", se[ia[1]]))
cat(sprintf("  se[transplanted: marker_effect] = %.6g\n",
            sqrt(sum(V[ia, ia]))))
cat(sprintf("  convergence = %d, knots = %s\n", fit$convergence,
            paste(sprintf("%.6g", unique(knots[[1]])), collapse = ", ")))

# --- the model as written above, from JM's estimates ---------------------
lo <- min(knots[[1]])
hi <- max(knots[[1]])
basis <- function(k, t) {
  splineDesign(knots[[k]], pmin(pmax(t, lo), hi), ord = 4, outer.ok = TRUE)
}
# the model's parameters: the line's means, the noise sd, b's covariance,
# each mode's association and the log of its baseline hazard
pars <- list(betas = co$betas, sigma = co$sigma, D = D, alpha = alpha,
             log_base = function(k, t) as.vector(basis(k, t) %*% gam[[k]]))
# log h_k at times t (length n) and nodes b (m x 2): an n x m matrix
log_h <- function(k, t, b) {
  pars$log_base(k, t) +
    pars$alpha[[k]] * (outer(rep(pars$betas[[1]], length(t)), b[, 1], "+") +
                       outer(t, pars$betas[[2]] + b[, 2]))
}
gl <- gauss.quad(20, "legendre")
cuts <- sort(unique(knots[[1]]))
# Gauss-Legendre nodes and weights on [s, e], 20 a piece between knots
rule <- function(s, e) {
  edges <- sort(unique(c(s, cuts[cuts > s & cuts < e], e)))
  t <- c()
  wt <- c()
  for (j in seq_len(length(edges) - 1)) {
    h <- (edges[j + 1] - edges[j]) / 2
    t <- c(t, edges[j] + h * (gl$nodes + 1))
    wt <- c(wt, h * gl$weights)
  }
  list(t = t, w = wt)
}
# total cumulative hazard from s to e at nodes b
cum_h <- function(s, e, b) {
  if (e <= s) return(rep(0, nrow(b)))
  r <- rule(s, e)
  total <- 0
  for (k in seq_along(modes)) total <- total + exp(log_h(k, r$t, b))
  as.vector(r$w %*% total)
}
log_prior <- function(b) {
  -0.5 * rowSums((b %*% solve(pars$D)) * b) - log(2 * pi) -
    0.5 * log(det(pars$D))
}
log_readings <- function(b, t, y) {
  m <- outer(rep(pars$betas[[1]], length(t)), b[, 1], "+") +
    outer(t, pars$betas[[2]] + b[, 2])
  colSums(matrix(dnorm(y, m, pars$sigma, log = TRUE), nrow = length(t)))
}
# the log of the patient's joint density at nodes b: prior, readings,
# survival to u and the event at u (mode k, or none)
log_joint <- function(b, t, y, u, k = NULL) {
  out <- log_prior(b) + log_readings(b, t, y) - cum_h(0, u, b)
  if (!is.null(k)) out <- out + as.vector(log_h(k, u, b))
  out
}
gh <- gauss.quad(30, "hermite")
z <- as.matrix(expand.grid(gh$nodes, gh$nodes))
logw_z <- log(gh$weights)[row(matrix(0, 30, 30))] +
  log(gh$weights)[col(matrix(0, 30, 30))]
# nodes and log weights for the integral over b of exp(f(b))
nodes <- function(f) {
  g <- function(b) -f(matrix(b, 1))
  start <- optim(c(0, 0), g, method = "BFGS",
                 control = list(reltol = 1e-14, maxit = 1000))$par
  H <- optimHess(start, g)
  L <- t(chol(solve(H)))
  b <- sweep(sqrt(2) * z %*% t(L), 2, start, "+")
  list(b = b, logw = logw_z + rowSums(z^2) + log(2) + log(det(L)))
}
lse <- function(v) max(v) + log(sum(exp(v - max(v))))

ll <- 0
for (i in unique(pbc$id)) {
  rows <- pbc[pbc$id == i, ]
  u <- rows$years[1]
  k <- if (rows$status[1] == "alive") NULL else match(rows$status[1], modes)
  f <- function(b) log_joint(b, rows$year, rows$y, u, k)
  q <- nodes(f)
  ll <- ll + lse(q$logw + f(q$b))
}
cat(sprintf("  logLik at JM's estimates, worked out here = %.8f\n", ll))

# --- the chance of each mode for patients alive at an age ----------------
cases <- list(list(id = 2, given = 5), list(id = 25, given = 3),
              list(id = 93, given = 4))
print_cifs <- function() for (case in cases) {
  rows <- pbc[pbc$id == case$id & pbc$year <= case$given, ]
  u <- case$given
  f <- function(b) log_joint(b, rows$year, rows$y, u)
  q <- nodes(f)
  lw <- q$logw + f(q$b)
  p <- exp(lw - lse(lw))
  x <- u + c(1, 2, 4)
  cat(sprintf("case id = %d, given = %g, x = %s:\n", case$id, case$given,
              paste(x, collapse = ", ")))
  for (k in seq_along(modes)) {
    cif <- sapply(x, function(e) {
      r <- rule(u, e)
      # S(s | b) / S(u | b) at each time node and b node
      surv <- sapply(r$t, function(s) exp(-cum_h(u, s, q$b)))
      dens <- exp(t(log_h(k, r$t, q$b))) * surv
      sum(p * as.vector(dens %*% r$w))
    })
    cat(sprintf("  %s = %s\n", modes[k],
                paste(sprintf("%.10g", cif), collapse = ", ")))
  }
}
cat("JM's model at JM's estimates:\n")
print_cifs()

# --- SurPyval's model at its estimates ------------------------------------
# The same code with SurPyval's Weibull baselines, (beta / alpha) (t /
# alpha)^(beta - 1) exp(effect (m - marker_reference)), at the estimates
# of WeibullJointPH.fit on these data (surpyval 0.31.dev, typed in to all
# their digits): the cumulative incidence by its definition, for the
# model SurPyval fits, to check SurPyval's own working of it.
sp <- c(a = 0.48984151157018657, b = 0.18992631056176268,
        sd_a = 1.0003647649829397, sd_b = 0.1832865465123581,
        corr_a_b = 0.43837930011615606, sd_noise = 0.3470188632255005,
        dead_alpha = 34.93125094358623, dead_beta = 1.0269398477692466,
        dead_effect = 1.2338502319544762,
        transplanted_alpha = 65.44708386682149,
        transplanted_beta = 1.4604210575441516,
        transplanted_effect = 1.2105691465784787)
marker_reference <- 0.6031378278496586
cov_ab <- sp[["corr_a_b"]] * sp[["sd_a"]] * sp[["sd_b"]]
weibull <- list(c(sp[["dead_alpha"]], sp[["dead_beta"]]),
                c(sp[["transplanted_alpha"]], sp[["transplanted_beta"]]))
effects <- c(sp[["dead_effect"]], sp[["transplanted_effect"]])
pars <- list(
  betas = c(sp[["a"]], sp[["b"]]), sigma = sp[["sd_noise"]],
  D = matrix(c(sp[["sd_a"]]^2, cov_ab, cov_ab, sp[["sd_b"]]^2), 2),
  alpha = effects,
  log_base = function(k, t) {
    a <- weibull[[k]][1]
    b <- weibull[[k]][2]
    log(b / a) + (b - 1) * log(t / a) - effects[k] * marker_reference
  }
)
cat("SurPyval's model at SurPyval's estimates:\n")
print_cifs()
