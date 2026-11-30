# Reference values for surpyval/tests/reference/test_discrete_time_regression.py
# (R 4.3.3 with survival and discSurv): the discrete-time hazard regression
# as glm on person-period rows. Run: Rscript reference_r_discrete_time_regression.R
#
# The data were drawn once (set.seed(20261130), a cloglog hazard per count
# with a binary and a continuous covariate, random censoring from count 3,
# every fifth unit entered late) and are kept here as literals.
suppressMessages({library(survival); library(discSurv)})
x <- c(2, 3, 3, 1, 4, 4, 5, 1, 5, 1, 4, 3, 1, 1, 2, 1, 3, 3, 2, 4,  5, 3, 5, 4, 3, 6, 2, 5, 4, 7, 5, 5, 3, 3, 6, 3, 1, 5, 3, 1, 7,  3, 2, 1, 5, 1, 7, 2, 4, 2, 3, 5, 6, 1, 8, 5, 3, 3, 3, 3, 4, 2,  3, 4, 5, 3, 7, 1, 6, 4, 6, 2, 4, 4, 8, 3, 6, 3, 5, 2) 
c <- c(0L, 0L, 1L, 0L, 1L, 1L, 0L, 0L, 0L, 0L, 1L, 0L, 0L, 0L, 0L,  0L, 1L, 0L, 0L, 0L, 0L, 0L, 1L, 0L, 0L, 1L, 0L, 0L, 0L, 0L, 0L,  0L, 1L, 0L, 0L, 1L, 0L, 0L, 1L, 0L, 1L, 1L, 0L, 0L, 0L, 0L, 1L,  0L, 0L, 0L, 0L, 0L, 1L, 0L, 1L, 0L, 1L, 0L, 0L, 1L, 1L, 0L, 1L,  0L, 0L, 0L, 0L, 0L, 0L, 0L, 0L, 0L, 1L, 0L, 1L, 0L, 0L, 1L, 1L,  0L) 
z1 <- c(0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,  0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0,  1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,  0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1) 
z2 <- c(-0.74, 0.9, -0.84, -0.22, 0.57, 0.64, -0.48, -0.02, 0.31, 0.41,  -0.05, -0.23, -0.86, -0.08, -0.48, -0.97, -0.43, 0.66, -0.1,  -0.51, -0.06, -0.45, 0.4, 0.49, 0.48, 0.64, 0.14, -0.33, 0.88,  0.95, 0.14, -0.56, 0.54, 0.11, -0.53, 0.33, -0.87, 0.69, -0.22,  -0.66, 0.05, -0.44, -0.47, 0.36, -0.9, 0.9, 0.95, 0.87, -0.82,  -0.21, -0.54, 0.59, 0.53, -0.03, -0.27, -0.43, 0.93, 0.81, -0.42,  -0.8, -0.26, 0.45, 0.67, -0.96, -0.3, -0.72, 0.94, -0.93, 0.23,  -0.73, 0.88, -0.6, 0.29, -0.93, 0.91, -0.96, -0.52, -0.13, 0.82,  -0.57) 
tl <- c(0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 2,  0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0,  0, 0, 0, 2, 0, 0, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0,  0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1) 
N <- length(x)
pp <- do.call(rbind, lapply(1:N, function(i) {
  if (x[i] <= tl[i]) return(NULL)
  k <- (tl[i] + 1):x[i]
  data.frame(id = i, k = k, y = as.integer(c[i] == 0 & k == x[i]), z1 = z1[i], z2 = z2[i])
}))
pp_all <- pp
# No unit failed on count 8: the free baseline fixes its hazard at 0
# (alpha_8 = -inf), and glm is given the rows to count 7.
pp <- pp[pp$k <= 7, ]
# glm stops on the deviance's relative change, which leaves the
# coefficients good to about 1e-8 only (the deviance is flat at its
# maximum); three more Newton (Fisher scoring) steps from glm's answer
# take them to the double's precision.
polish <- function(fit) {
  X <- model.matrix(fit); y <- fit$y; fam <- fit$family
  off <- if (is.null(fit$offset)) 0 else fit$offset
  b <- coef(fit)
  for (it in 1:3) {
    eta <- off + drop(X %*% b); mu <- fam$linkinv(eta); d <- fam$mu.eta(eta)
    v <- fam$variance(mu)
    info <- crossprod(X, X * (d^2 / v))
    b <- b + drop(solve(info, crossprod(X, (y - mu) * d / v)))
  }
  eta <- off + drop(X %*% b); mu <- fam$linkinv(eta); d <- fam$mu.eta(eta)
  fit$coefficients <- b
  fit$vcov <- solve(crossprod(X, X * (d^2 / fam$variance(mu))))
  fit$ll <- sum(dbinom(y, 1, mu, log = TRUE))
  fit$dev <- -2 * fit$ll
  fit
}
f <- function(v) paste(sprintf("%.17g", v), collapse = ", ")
out <- function(name, v) cat(name, " = [", f(v), "]\n", sep = "")
q <- data.frame(k = c(3, 6), z1 = c(1, 0), z2 = c(0.2, -0.5))
for (link in c("cloglog", "logit", "probit")) {
  fam <- binomial(link)
  forms <- list(free = y ~ factor(k) - 1 + z1 + z2, constant = y ~ z1 + z2,
                log = y ~ log(k) + z1 + z2)
  for (b in names(forms)) {
    d <- if (b == "free") pp else pp_all
    fit <- polish(glm(forms[[b]], family = fam, data = d,
                      control = glm.control(epsilon = 1e-14, maxit = 100)))
    tag <- paste0(b, "_", link)
    out(paste0(tag, "_coef"), coef(fit))
    out(paste0(tag, "_vcov"), as.vector(fit$vcov))
    out(paste0(tag, "_loglik"), fit$ll)
    out(paste0(tag, "_aic"), 2 * length(coef(fit)) - 2 * fit$ll)
    # survival at the query: product of 1 - h over counts 1..k
    sfq <- sapply(1:2, function(r) {
      nd <- data.frame(k = 1:q$k[r], z1 = q$z1[r], z2 = q$z2[r])
      h <- predict(fit, newdata = nd, type = "response")
      prod(1 - h)
    })
    out(paste0(tag, "_sf"), sfq)
  }
}
# LR bounds on z1's coefficient (cloglog, free): the profile deviance by
# glm with z1's term as an offset, solved by uniroot
fit <- polish(glm(y ~ factor(k) - 1 + z1 + z2, family = binomial("cloglog"),
                  data = pp, control = glm.control(epsilon = 1e-14, maxit = 100)))
dev0 <- fit$dev; crit <- qchisq(0.95, 1)
prof <- function(b) polish(glm(y ~ factor(k) - 1 + z2 + offset(b * z1),
  family = binomial("cloglog"), data = pp,
  control = glm.control(epsilon = 1e-14, maxit = 100)))$dev - dev0 - crit
b <- coef(fit)["z1"]; se <- sqrt(fit$vcov["z1", "z1"])
lo <- uniroot(prof, c(b - 4 * se, b), tol = 1e-12)$root
hi <- uniroot(prof, c(b, b + 4 * se), tol = 1e-12)$root
out("lr_z1_cloglog_free", c(lo, hi))
# The Kaplan-Meier estimate with delayed entry (no covariates)
km <- survfit(Surv(tl, x, 1 - c) ~ 1)
out("km_sf", summary(km, times = 1:7)$surv)
# discSurv's expansion of the units entered at 0 gives the same rows
s0 <- tl == 0
dl <- dataLong(data.frame(x = x[s0], ev = 1 - c[s0], z1 = z1[s0], z2 = z2[s0]),
               timeColumn = "x", eventColumn = "ev", timeAsFactor = FALSE)
dl <- dl[dl$timeInt <= 7, ]
fit2 <- polish(glm(y ~ factor(timeInt) - 1 + z1 + z2, family = binomial("logit"),
                   data = dl, control = glm.control(epsilon = 1e-14, maxit = 100)))
out("datalong_free_logit_coef", coef(fit2))
