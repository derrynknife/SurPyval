# Reference results from R for recurrent events of several types with a
# Cox (unspecified) baseline per type: CauseSpecificAndersenGill, each
# event type fitted by the Andersen-Gill model to its own events, an item
# at risk of each type over its whole observation window (the other
# types' events are not events of that type), the standard errors robust
# with each item a cluster.
#
# Writes surpyval/tests/reference/data/r_recurrent_cause_cox.json, with
# the fixture, the software, its version, the call and the values of each
# entry. Generated with R 4.3.3, survival 3.5.8 and jsonlite 1.8.8.
#
#     python scripts/reference/make_fixtures.py
#     Rscript scripts/reference/reference_r_recurrent_cause_cox.R
#
# Run from the repository root, after make_fixtures.py. The data are
# simulated here (seed 20261201) and kept as the shared fixture
# "recurrent_types"; the script stops if its draws differ from the
# fixture.
#
# Re-running reproduces the file byte for byte: the data are drawn from
# R's default generator (Mersenne-Twister, Inversion) after a fixed
# seed, which gives the same draws on every platform, and every time is
# rounded to a whole number (so there are ties, and Efron's and
# Breslow's handling of them differ) and every covariate to one decimal
# place, so the data are stored exactly.
#
# The data: 40 items, each observed from 0 to a whole number of time
# units in [60, 120], with fixed covariates x1 (0 / 1) and x2, and x3, 0
# up to a switch time and 1 after it (a covariate that changes over
# time). Events of two types, "a" and "b", are drawn as Poisson processes
# with rates depending on x1 and x2 and on a gamma frailty shared by an
# item's two types (so an item's events are correlated, within and across
# types, and the robust and model-based variances differ). An item's
# events at a time already taken by another of its events are dropped.
# The rows are the counting-process rows of each item: cut at each of its
# events (of either type) and at its switch time.
#
# The fits, for each type k, ev_k = (event of type k on the row):
#
#   coxph(Surv(start, stop, ev_k) ~ x1 + x2 + cluster(id), ties)
#   coxph(Surv(start, stop, ev_k) ~ x1 + x2 + x3 + cluster(id), "efron")
#
# the first under Efron's and Breslow's ties, and the joint robust
# covariance of every type's coefficients from the stacked fit, a stratum
# per type with its own coefficients:
#
#   coxph(Surv(start, stop, ev) ~ x1_a + x2_a + x1_b + x2_b + strata(type)
#         + cluster(id))
#
# whose coefficients are checked here against the separate fits (1e-8).
# For the first fit, the curves exp(beta'z) Lambda_0k(t) of each type
# from survfit(fit, newdata) at a few times and covariate rows, their
# total over the types, and the robust standard error of each type's
# curve and of the total (Lin, Wei, Yang and Ying 2000). survfit's own
# standard error with cluster(id) is not that (DECISIONS.md, and
# reference_r_recurrent_cox_bounds.R), so the robust one is worked out
# here as the infinitesimal jackknife from R's own estimates: each item's
# weight moved by +-h in every type's fit at once, the fits redone
# (coxph with weights), the curves read from survfit, and the derivative
# the central difference; the standard error is the square root of the
# sum over items of the squared derivatives. With h = 1e-4 the error of
# the difference is about h^2 times the third derivative; the values at
# h = 2e-4 (four times that error) are printed beside, and the largest
# relative change is recorded with the values.

suppressPackageStartupMessages({
    library(survival)
    library(jsonlite)
})

data_dir <- file.path("surpyval", "tests", "reference", "data")
if (!dir.exists(data_dir)) {
    stop("Run from the repository root (", data_dir, " not found)")
}

# -- the data -----------------------------------------------------------

set.seed(20261201)
n_items <- 40
x1 <- rbinom(n_items, 1, 0.5)
x2 <- round(rnorm(n_items), 1)
tau <- round(runif(n_items, 60, 120))
switch_at <- round(runif(n_items, 10, 50))
frailty <- rgamma(n_items, shape = 2, rate = 2)
rate <- list(
    a = 0.02 * exp(0.7 * x1 - 0.3 * x2),
    b = 0.015 * exp(-0.4 * x1 + 0.5 * x2)
)
rows <- NULL
for (i in seq_len(n_items)) {
    times <- NULL
    types <- NULL
    for (k in names(rate)) {
        count <- rpois(1, frailty[i] * rate[[k]][i] * tau[i])
        drawn <- ceiling(runif(count, 0, tau[i]))
        times <- c(times, drawn)
        types <- c(types, rep(k, count))
    }
    order_ <- order(times)
    times <- times[order_]
    types <- types[order_]
    keep <- !duplicated(times) & times < tau[i]
    times <- times[keep]
    types <- types[keep]
    cuts <- sort(unique(c(times, if (switch_at[i] < tau[i]) switch_at[i])))
    stops <- c(cuts, tau[i])
    starts <- c(0, cuts)
    hit <- match(stops, times)
    rows <- rbind(rows, data.frame(
        id = i,
        start = starts,
        stop = stops,
        event = as.integer(!is.na(hit)),
        type = ifelse(is.na(hit), NA, types[hit]),
        x1 = x1[i],
        x2 = x2[i],
        x3 = as.numeric(starts >= switch_at[i]),
        stringsAsFactors = FALSE
    ))
}
rownames(rows) <- NULL
fx <- fromJSON(file.path(data_dir, "fixtures.json"))
kept <- as.data.frame(fx$recurrent_types$columns, stringsAsFactors = FALSE)
for (col in c("id", "start", "stop", "event", "x1", "x2", "x3")) {
    stopifnot(isTRUE(all.equal(as.numeric(kept[[col]]),
                               as.numeric(rows[[col]]), tolerance = 0)))
}
stopifnot(identical(is.na(kept$type), is.na(rows$type)),
          all(kept$type == rows$type, na.rm = TRUE))
type_names <- c("a", "b")
for (k in type_names) {
    rows[[paste0("ev_", k)]] <- as.integer(rows$event == 1 &
                                           !is.na(rows$type) &
                                           rows$type == k)
}
cat("rows:", nrow(rows), " events a:", sum(rows$ev_a), " b:",
    sum(rows$ev_b), "\n")

# -- the fits -----------------------------------------------------------

control <- coxph.control(eps = 1e-14, iter.max = 100, toler.chol = 1e-15)
times <- c(10, 30, 60, 100)
newdata <- data.frame(x1 = c(0, 1), x2 = c(0, 0.5))

matrix_rows <- function(m) {
    m <- unname(as.matrix(m))
    lapply(seq_len(nrow(m)), function(k) m[k, ])
}

fixed_formula <- function(k, weighted = FALSE) {
    as.formula(paste0("Surv(start, stop, ev_", k, ") ~ x1 + x2"))
}

fit_type <- function(k, ties, data = rows, weights = NULL) {
    f <- fixed_formula(k)
    if (is.null(weights)) {
        coxph(f, data, ties = ties, control = control)
    } else {
        data$w <- weights
        environment(f) <- environment()
        coxph(f, data, ties = ties, weights = w, control = control)
    }
}

# The curve of a fit at the times, a row per time and a column per
# newdata row.
curve <- function(fit) {
    sf <- survfit(fit, newdata = newdata, se.fit = FALSE)
    H <- as.matrix(sf$cumhaz)
    t(sapply(times, function(t) {
        j <- sum(sf$time <= t)
        if (j == 0) rep(0, nrow(newdata)) else H[j, ]
    }))
}

# Every type's curve, and their total, with each item's weight w.
curves <- function(ties, w) {
    each <- lapply(type_names, function(k) curve(fit_type(k, ties, rows, w)))
    names(each) <- type_names
    each$total <- Reduce(`+`, each[type_names])
    each
}

jackknife <- function(ties, h) {
    total <- NULL
    for (i in unique(rows$id)) {
        up <- rep(1, nrow(rows))
        down <- up
        up[rows$id == i] <- 1 + h
        down[rows$id == i] <- 1 - h
        hi <- curves(ties, up)
        lo <- curves(ties, down)
        d2 <- lapply(names(hi), function(k) ((hi[[k]] - lo[[k]]) / (2 * h))^2)
        names(d2) <- names(hi)
        total <- if (is.null(total)) d2 else
            mapply(`+`, total, d2, SIMPLIFY = FALSE)
    }
    lapply(total, sqrt)
}

refs <- list()

for (ties in c("efron", "breslow")) {
    out <- list()
    for (k in type_names) {
        clustered <- update(fixed_formula(k), . ~ . + cluster(id))
        fit <- coxph(clustered, rows, ties = ties, control = control)
        out[[k]] <- list(
            coef = unname(coef(fit)),
            naive_covariance = matrix_rows(fit$naive.var),
            robust_covariance = matrix_rows(fit$var),
            loglik = fit$loglik[2]
        )
    }
    # The joint robust covariance, from the stacked rows
    stacked <- do.call(rbind, lapply(type_names, function(k) {
        s <- rows
        s$ev <- s[[paste0("ev_", k)]]
        s$stype <- k
        for (other in type_names) {
            on <- as.numeric(other == k)
            s[[paste0("x1_", other)]] <- s$x1 * on
            s[[paste0("x2_", other)]] <- s$x2 * on
        }
        s
    }))
    joint <- coxph(
        Surv(start, stop, ev) ~ x1_a + x2_a + x1_b + x2_b + strata(stype) +
            cluster(id),
        stacked, ties = ties, control = control
    )
    stopifnot(isTRUE(all.equal(
        unname(coef(joint)), c(out$a$coef, out$b$coef), tolerance = 1e-8
    )))
    H <- curves(ties, rep(1, nrow(rows)))
    se <- jackknife(ties, 1e-4)
    se2 <- jackknife(ties, 2e-4)
    change <- max(sapply(names(se), function(k) {
        max(abs(se2[[k]] - se[[k]]) / ifelse(se[[k]] > 0, se[[k]], 1))
    }))
    cat(sprintf("%s: max relative change of the se at h = 2e-4: %.2e\n",
                ties, change))
    values <- list(
        joint_robust_covariance = matrix_rows(joint$var),
        times = times,
        newdata = matrix_rows(newdata)
    )
    for (k in type_names) {
        values[[paste0("coef_", k)]] <- out[[k]]$coef
        values[[paste0("naive_covariance_", k)]] <- out[[k]]$naive_covariance
        values[[paste0("robust_covariance_", k)]] <-
            out[[k]]$robust_covariance
        values[[paste0("loglik_", k)]] <- out[[k]]$loglik
    }
    for (k in names(H)) {
        values[[paste0("cumhaz_", k)]] <- matrix_rows(H[[k]])
        values[[paste0("robust_se_", k)]] <- matrix_rows(se[[k]])
    }
    values$jackknife_relative_change <- change
    refs[[paste0("fixed_", ties)]] <- list(
        fixture = "recurrent_types",
        software = "R survival",
        version = as.character(packageVersion("survival")),
        call = paste0(
            "per type k: coxph(Surv(start, stop, ev_k) ~ x1 + x2 + ",
            "cluster(id), ties = '", ties, "'); joint covariance from the ",
            "stacked fit ~ x1_a + x2_a + x1_b + x2_b + strata(type) + ",
            "cluster(id); curves from survfit(fit, newdata); robust se ",
            "by the infinitesimal jackknife of R's estimates (h = 1e-4)"
        ),
        settings = list(ties = ties, eps = 1e-14),
        values = values
    )
}

# Covariates that change over time (start-stop rows), Efron's ties.
values <- list()
for (k in type_names) {
    f <- as.formula(paste0(
        "Surv(start, stop, ev_", k, ") ~ x1 + x2 + x3 + cluster(id)"
    ))
    fit <- coxph(f, rows, ties = "efron", control = control)
    values[[paste0("coef_", k)]] <- unname(coef(fit))
    values[[paste0("naive_covariance_", k)]] <- matrix_rows(fit$naive.var)
    values[[paste0("robust_covariance_", k)]] <- matrix_rows(fit$var)
    values[[paste0("loglik_", k)]] <- fit$loglik[2]
}
refs[["tvc_efron"]] <- list(
    fixture = "recurrent_types",
    software = "R survival",
    version = as.character(packageVersion("survival")),
    call = paste0(
        "per type k: coxph(Surv(start, stop, ev_k) ~ x1 + x2 + x3 + ",
        "cluster(id), ties = 'efron')"
    ),
    settings = list(ties = "efron", eps = 1e-14),
    values = values
)

out <- list(
    generator = "scripts/reference/reference_r_recurrent_cause_cox.R",
    R = R.version.string,
    references = refs
)
text <- toJSON(out, auto_unbox = TRUE, digits = NA, na = "null",
               pretty = TRUE, null = "null")
writeLines(text, file.path(data_dir, "r_recurrent_cause_cox.json"))
cat("wrote", file.path(data_dir, "r_recurrent_cause_cox.json"), "\n")
