# Reference values from R for the robust standard error of a
# recurrent-event Cox model's scaled cumulative baseline, each subject a
# cluster: RecurrentCoxModel.cif_cb (Lin, Wei, Yang and Ying 2000) for
# AndersenGill, PrenticeWilliamsPeterson (total and gap time) and
# WeiLinWeissfeld. Prints the values typed into
# surpyval/tests/reference/test_recurrent_cox_bounds.py. Generated with
# R 4.3.3 and survival 3.5.8; needs survival only.
#
#     Rscript scripts/reference/reference_r_recurrent_cox_bounds.R
#
# The data and fits are those of reference_r_recurrent_cox.R (survival's
# bladder2 and bladder, rx + size + number), each under Efron's and
# Breslow's ties.
#
# What R's survfit gives is not this standard error. For a coxph fit with
# cluster(id), survfit(fit, newdata) (survival 3.5.8, coxsurv.fit) adds
# the model-based (Tsiatis) variance of the baseline to the coefficients'
# robust covariance carried through the curve: only the coefficients'
# part allows for an item's events being dependent, and the cluster is
# not used for the baseline. Its values are printed (survfit_hybrid) for
# the record, and DECISIONS.md says why SurPyval does not match them.
#
# The Lin-Wei-Yang-Ying variance is the infinitesimal jackknife: the sum
# over the subjects of the square of the derivative of the estimate,
# exp(beta'z) Lambda_0(t) as survfit(fit, newdata) gives it, in the
# subject's case weight. It is worked out here from R's own estimate:
# each subject's weight moved by +-h, the model refitted (coxph with
# weights, the coefficients included) and the curve read from survfit,
# the derivative the central difference. With h = 1e-4 the difference's
# error is about h^2 times the third derivative, which the values printed
# beside (h = 2e-4: four times that error) bound: they move by at most
# 6.3e-9 relative, so the error at h = 1e-4 is about 2e-9, and the test
# compares at 1e-7.

suppressPackageStartupMessages(library(survival))

times <- c(5, 10, 20, 40)
newdata <- data.frame(rx = c(1, 2), size = c(1, 3), number = c(1, 2))
control <- coxph.control(eps = 1e-14, iter.max = 100, toler.chol = 1e-15)

gap_rows <- within(bladder2, gap <- stop - start)
fits <- list(
    ag = list(Surv(start, stop, event) ~ rx + size + number, bladder2),
    pwp_total = list(
        Surv(start, stop, event) ~ rx + size + number + strata(enum),
        bladder2
    ),
    pwp_gap = list(
        Surv(gap, event) ~ rx + size + number + strata(enum), gap_rows
    ),
    wlw = list(Surv(stop, event) ~ rx + size + number + strata(enum), bladder)
)

# The curve at the times, a column per (stratum, newdata row), strata in
# order and the rows within each.
curve <- function(fit) {
    sf <- survfit(fit, newdata = newdata, se.fit = FALSE)
    strata <- if (is.null(sf$strata)) "all" else names(sf$strata)
    out <- NULL
    for (s in seq_along(strata)) {
        one <- if (strata[s] == "all") sf else sf[s, ]
        H <- as.matrix(one$cumhaz)
        at <- sapply(times, function(t) {
            k <- sum(one$time <= t)
            if (k == 0) rep(0, nrow(newdata)) else H[k, ]
        })
        out <- cbind(out, t(matrix(at, nrow = nrow(newdata))))
    }
    list(values = out, strata = strata)
}

jackknife <- function(formula, data, ties, h) {
    data$w <- 1
    # coxph evaluates the weights in the formula's environment
    environment(formula) <- environment()
    fit <- coxph(formula, data, ties = ties, weights = w, control = control)
    ids <- unique(data$id)
    total <- 0
    for (i in ids) {
        side <- function(step) {
            moved <- data
            moved$w[moved$id == i] <- 1 + step
            environment(formula) <- environment()
            refit <- coxph(
                formula, moved, ties = ties, weights = w,
                init = coef(fit), control = control
            )
            curve(refit)$values
        }
        total <- total + ((side(h) - side(-h)) / (2 * h))^2
    }
    sqrt(total)
}

hybrid <- function(formula, data, ties) {
    clustered <- update(formula, . ~ . + cluster(id))
    fit <- coxph(clustered, data, ties = ties)
    sf <- survfit(fit, newdata = newdata)
    strata <- if (is.null(sf$strata)) "all" else names(sf$strata)
    out <- NULL
    for (s in seq_along(strata)) {
        one <- if (strata[s] == "all") sf else sf[s, ]
        se <- as.matrix(one$std.err)
        at <- sapply(times, function(t) {
            k <- sum(one$time <= t)
            if (k == 0) rep(0, nrow(newdata)) else se[k, ]
        })
        out <- cbind(out, t(matrix(at, nrow = nrow(newdata))))
    }
    out
}

show <- function(name, m) {
    cat(sprintf("    %s:\n", name))
    for (r in seq_len(nrow(m))) {
        cat("      ", paste(sprintf("%.10e", m[r, ]), collapse = ", "), "\n")
    }
}

cat(R.version.string, "survival", as.character(packageVersion("survival")),
    "\n")
cat("times:", times, "\n")
cat("rows: one per time; columns (stratum, newdata row) in order\n")
for (name in names(fits)) {
    for (ties in c("efron", "breslow")) {
        formula <- fits[[name]][[1]]
        data <- fits[[name]][[2]]
        fit <- coxph(formula, data, ties = ties, control = control)
        H <- curve(fit)
        se <- jackknife(formula, data, ties, 1e-4)
        se2 <- jackknife(formula, data, ties, 2e-4)
        cat(sprintf("%s, ties = %s; strata: %s\n", name, ties,
            paste(H$strata, collapse = " ")))
        show("cumhaz", H$values)
        show("robust_se", se)
        cat(sprintf("    max relative change at h = 2e-4: %.2e\n",
            max(abs(se2 - se) / ifelse(se > 0, se, 1))))
        show("survfit_hybrid", hybrid(formula, data, ties))
    }
}
