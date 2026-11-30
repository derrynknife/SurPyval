# Reference values for a joint model on a natural cubic spline path,
# printed for surpyval/tests/reference/test_joint_spline.py.
#
#     R_LIBS_USER=<library with JM> Rscript scripts/reference/reference_r_joint_spline.R
#
# Written with R 4.3.3, JM 1.5.2, nlme and survival (the versions are
# printed). Takes a few minutes.
#
# The Mayo PBC trial (surpyval/datasets/pbc2.csv; the pbc2 of JM): the
# marker is log serum bilirubin; the fleet's mean curve is a natural cubic
# spline in years, ns(year, 3) (two interior knots at the 1/3 and 2/3
# quantiles of the reading ages, the boundary at their range), and each
# patient has a level and a rate of its own (random = ~ year | id). The
# event is death (transplanted or alive: censored); the treatment
# (D-penicillamine) enters the hazard only. jointModel(method =
# "weibull-PH-aGH") has the Weibull proportional hazards
#
#     h(t) = sigma.t t^(sigma.t - 1) exp(g0 + g1 drug + alpha m(t)),
#
# m the patient's curve. SurPyval's JointPH(Weibull, SplinePath.natural(df=3),
# varying=("level", "rate")) is the same model: its spline (level + rate t
# + two bends, each 0 up to its knot) spans the same functions as ns's
# basis and an intercept, on the same knots, and is a straight line past
# the boundary as ns is. So the fleet's curve is compared by its values
# (printed at whole years), not its coefficients. SurPyval's Weibull is
# (beta / alpha) (t / alpha)^(beta - 1): beta = sigma.t, and its alpha at
# a marker of 0 is exp(-g0 / sigma.t).
#
# The likelihood is by pseudo-adaptive Gauss-Hermite quadrature (15 points
# a dimension) and 15-point Gauss-Kronrod for the cumulative hazard, the
# EM and quasi-Newton searches run to tolerances of 1e-9 (tol1, tol2) and
# 1e-12 (tol3), as for reference_r_joint_links.R.
suppressPackageStartupMessages({
  library(JM)
})
cat("R ", R.version$major, ".", R.version$minor,
    " JM ", as.character(packageVersion("JM")),
    " nlme ", as.character(packageVersion("nlme")),
    " survival ", as.character(packageVersion("survival")), "\n", sep = "")

pbc <- read.csv("surpyval/datasets/pbc2.csv", check.names = FALSE)
pbc$treated <- as.numeric(pbc$drug == "D-penicil")
pbc$y <- log(pbc$serBilir)
pbc.id <- pbc[!duplicated(pbc$id), ]

basis <- ns(pbc$year, 3)
cat(sprintf("knots = %s; boundary = %s\n",
            paste(sprintf("%.12g", attr(basis, "knots")), collapse = ", "),
            paste(sprintf("%.12g", attr(basis, "Boundary.knots")),
                  collapse = ", ")))

lmeFit <- lme(y ~ ns(year, 3), random = ~ year | id, data = pbc,
              control = lmeControl(opt = "optim"))
coxFit <- coxph(Surv(years, status2) ~ treated, data = pbc.id, x = TRUE)
control <- list(GHk = 15, GKk = 15, iter.EM = 200, iter.qN = 1000,
                tol1 = 1e-9, tol2 = 1e-9, tol3 = 1e-12,
                numeriDeriv = "cd", eps.Hes = 1e-5)
fit <- jointModel(lmeFit, coxFit, timeVar = "year",
                  method = "weibull-PH-aGH", control = control)

co <- fit$coefficients
D <- co$D
out <- c(sd_level = sqrt(D[1, 1]), sd_rate = sqrt(D[2, 2]),
         corr_level_rate = D[1, 2] / sqrt(D[1, 1] * D[2, 2]),
         sd_noise = co$sigma,
         alpha = exp(-co$gammas[[1]] / co$sigma.t), beta = co$sigma.t,
         treated = co$gammas[[2]], marker_effect = co$alpha[[1]])
for (n in names(out)) cat(sprintf("  %s = %.10g\n", n, out[[n]]))
# the fleet's mean curve, ns's columns at whole years (linear past the
# boundary, as the fit takes it)
ages <- 0:14
X <- cbind(1, predict(basis, ages))
cat(sprintf("  mean curve at %s:\n    %s\n", paste(ages, collapse = ", "),
            paste(sprintf("%.10g", as.vector(X %*% co$betas)),
                  collapse = ", ")))
cat(sprintf("  logLik = %.8f\n", as.numeric(logLik(fit))))
se <- sqrt(diag(vcov(fit)))
keep <- grep("^T\\.(treated|alpha)$", names(se))
for (k in keep) cat(sprintf("  se[%s] = %.6g\n", names(se)[k], se[k]))
cat(sprintf("  convergence = %d\n", fit$convergence))
