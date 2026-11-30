# Reference results from R for the covariate selection around a
# penalised Cox fit: sure_screening (R SIS), stability_selection and its
# bound (R stabs) and the adaptive lasso of penalty_path (R glmnet with
# penalty.factor).
#
# Writes surpyval/tests/reference/data/screening_selection_r.json, which
# surpyval/tests/reference/test_screening_selection.py reads: the data
# each reference was computed on (rounded, so that the stored
# decimals are the data), the software, its version, the call and the
# values. Generated with R 4.3.3, SIS 1.5, stabs 0.7.1, glmnet 4.1.8 and
# survival 3.5.8.
#
#     Rscript scripts/reference/reference_r_screening_selection.R
#
# Run from the repository root. Needs survival, SIS, stabs, glmnet and
# jsonlite. Re-running reproduces the file byte for byte.
#
# * SIS: SIS(x, y, family = "cox", iter = FALSE)'s first ranking
#   (ix_list[[1]], of which sis.ix0 is the first nsis) and the utility it
#   ranks by, abs(cor(x, time)) (SIS:::margcoef), on a wide seeded data
#   set (100 units, 200 covariates) and on the Rossi data; and the
#   likelihood utility SIS uses in its iterated screening, coxph's
#   maximised partial log-likelihood with each covariate alone
#   (SIS:::mg with no conditioning covariates, Efron ties).
# * stabs: stabsel_parameters over a grid of p, B and two of q, cutoff
#   and PFER, for the unimodal bound and for assumption = "none"; and
#   stabsel(..., fitfun = glmnet.lasso, args.fitfun = list(family =
#   "cox", ...)) with folds given, so that SurPyval can be handed the same
#   complementary pairs. glmnet.control(fdev = 0, devmax = 1) stops
#   glmnet ending a path early when the deviance barely moves (SurPyval
#   follows every penalty), and lambda.min.ratio = 1e-3 is SurPyval's
#   min_ratio.
# * glmnet: the Cox lasso with penalty.factor = 1 / abs(b * s)^gamma, b
#   coxph's estimates (Breslow ties, glmnet's only ones) and s the
#   covariates' standard deviations with divisor n (glmnet's
#   standardisation); thresh = 1e-30, as the other glmnet references.
#   glmnet rescales the factors to sum to the number of covariates, so
#   SurPyval's penalizer is its lambda times p / sum(pf); both are
#   stored.

suppressPackageStartupMessages({
    library(survival)
    library(SIS)
    library(stabs)
    library(glmnet)
    library(jsonlite)
})

data_dir <- file.path("surpyval", "tests", "reference", "data")
if (!dir.exists(data_dir)) {
    stop("Run from the repository root (", data_dir, " not found)")
}
RNGkind("Mersenne-Twister", "Inversion", "Rejection")

versions <- list(
    R = R.version.string,
    survival = as.character(packageVersion("survival")),
    SIS = as.character(packageVersion("SIS")),
    stabs = as.character(packageVersion("stabs")),
    glmnet = as.character(packageVersion("glmnet"))
)

matrix_rows <- function(m) {
    m <- unname(as.matrix(m))
    lapply(seq_len(nrow(m)), function(k) m[k, ])
}

# The data -------------------------------------------------------------

rossi <- read.csv(file.path("surpyval", "datasets", "rossi.csv"))
rossi_cols <- c("fin", "age", "race", "wexp", "mar", "paro", "prio")

# Covariates rounded to four decimals (stored as whole numbers of 1e-4,
# Z_1e4) and right-censored times to eight significant digits; the hazard
# is exp(Z %*% beta).
simulate <- function(seed, n, p, beta) {
    set.seed(seed)
    Z <- round(matrix(rnorm(n * p), n, p) * 1e4) / 1e4
    life <- rexp(n, rate = exp(drop(Z %*% beta)))
    censor <- rexp(n, rate = 0.3)
    time <- signif(pmin(life, censor), 8)
    status <- as.numeric(life <= censor)
    list(Z = Z, time = time, status = status)
}
beta_wide <- numeric(200)
beta_wide[c(4, 8)] <- c(1, -1)
wide <- simulate(20261130, 100, 200, beta_wide)
beta_narrow <- numeric(12)
beta_narrow[1:3] <- c(1, -0.8, 0.6)
narrow <- simulate(20261201, 100, 12, beta_narrow)
stopifnot(
    !anyDuplicated(wide$time), !anyDuplicated(narrow$time),
    sum(wide$status) > 50, sum(narrow$status) > 50
)

data_sets <- list(
    rossi = list(
        source = "surpyval/datasets/rossi.csv",
        x = rossi$week, status = rossi$arrest,
        Z_1e4 = matrix_rows(as.matrix(rossi[, rossi_cols]) * 1e4),
        columns = rossi_cols
    ),
    wide = list(
        source = paste(
            "seed 20261130: 100 units, 200 N(0, 1) covariates rounded to",
            "1e-4; hazard exp(z4 - z8), censoring Exp(0.3); times rounded",
            "to 8 significant digits"
        ),
        x = wide$time, status = wide$status,
        Z_1e4 = matrix_rows(round(wide$Z * 1e4))
    ),
    narrow = list(
        source = paste(
            "seed 20261201: 100 units, 12 N(0, 1) covariates rounded to",
            "1e-4; hazard exp(z1 - 0.8 z2 + 0.6 z3), censoring Exp(0.3);",
            "times rounded to 8 significant digits"
        ),
        x = narrow$time, status = narrow$status,
        Z_1e4 = matrix_rows(round(narrow$Z * 1e4))
    )
)
as_data <- function(name) {
    d <- data_sets[[name]]
    Z <- do.call(rbind, d$Z_1e4) / 1e4
    list(Z = Z, y = Surv(d$x, d$status))
}

refs <- list()

# SIS --------------------------------------------------------------------

sis_case <- function(id, name) {
    d <- as_data(name)
    Z <- d$Z
    colnames(Z) <- paste0("V", seq_len(ncol(Z)))
    # The screening, then SIS's SCAD fit of the kept columns (not used).
    fit <- suppressWarnings(SIS(Z, d$y, family = "cox", iter = FALSE))
    utility <- drop(SIS:::margcoef(scale(Z), d$y, family = "cox",
                                   null.model = FALSE, iterind = 0))
    ones <- rep(1, nrow(Z))
    loglik <- sapply(seq_len(ncol(Z)), SIS:::mg, x = Z, y = d$y,
                     ones = ones, family = "cox", condind = NULL)
    refs[[id]] <<- list(
        data = name,
        software = "R SIS",
        version = versions$SIS,
        call = "SIS(x, y, family = 'cox', iter = FALSE)",
        settings = list(
            ranking = paste(
                "ix_list[[1]]: the columns (from 1) by abs(cor(x, time)),",
                "largest first; sis.ix0 its first nsis"
            ),
            utility = "SIS:::margcoef(scale(x), y, 'cox', iterind = 0)",
            loglik = paste(
                "SIS:::mg(j, x, y, ones, 'cox', condind = NULL):",
                "coxph(y ~ x[, j])$loglik[2], Efron ties"
            )
        ),
        values = list(
            ranking = fit$ix_list[[1]],
            sis_ix0 = fit$sis.ix0,
            nsis = length(fit$sis.ix0),
            utility = unname(utility),
            loglik = unname(loglik)
        )
    )
}
sis_case("sis_wide", "wide")
sis_case("sis_rossi", "rossi")

# stabs: the parameters ------------------------------------------------

parameter_cases <- list()
add_parameters <- function(p, B, assumption, q = NULL, cutoff = NULL,
                           PFER = NULL) {
    args <- list(p = p, B = B, assumption = assumption,
                 sampling.type = "SS")
    if (!is.null(q)) args$q <- q
    if (!is.null(cutoff)) args$cutoff <- cutoff
    if (!is.null(PFER)) args$PFER <- PFER
    out <- tryCatch(do.call(stabsel_parameters, args),
                    error = function(e) conditionMessage(e))
    case <- list(p = p, B = B, assumption = assumption,
                 q = q, cutoff = cutoff, PFER = PFER)
    if (is.character(out)) {
        case$error <- out
    } else {
        theta <- out$q / p
        exact <- if (assumption == "none") {
            out$q^2 / p / (2 * out$cutoff - 1)
        } else {
            out$q^2 / p / stabs:::um_const(out$cutoff, B, theta = theta)
        }
        case$result <- list(q = out$q, cutoff = out$cutoff,
                            PFER = out$PFER,
                            specifiedPFER = out$specifiedPFER,
                            bound = exact)
    }
    parameter_cases[[length(parameter_cases) + 1]] <<- case
}
for (assumption in c("unimodal", "none")) {
    for (p in c(10, 50, 200, 1000)) {
        for (B in c(10, 50, 100)) {
            for (q in unique(round(p * c(0.05, 0.1, 0.2, 0.4, 0.7)))) {
                if (q < 1) next
                for (cutoff in c(0.55, 0.6, 0.65, 0.75, 0.76, 0.8, 0.9, 1)) {
                    add_parameters(p, B, assumption, q = q, cutoff = cutoff)
                }
                for (PFER in c(0.1, 0.5, 1, 2, 5)) {
                    add_parameters(p, B, assumption, q = q, PFER = PFER)
                }
            }
            for (cutoff in c(0.6, 0.65, 0.75, 0.8, 0.9)) {
                for (PFER in c(0.5, 1, 2, 5)) {
                    add_parameters(p, B, assumption, cutoff = cutoff,
                                   PFER = PFER)
                }
            }
        }
    }
}
refs[["stabsel_parameters"]] <- list(
    software = "R stabs",
    version = versions$stabs,
    call = paste(
        "stabsel_parameters(p, B = B, assumption = assumption,",
        "sampling.type = 'SS', <two of q, cutoff, PFER>)"
    ),
    settings = list(
        PFER = "stabs' PFER, signif(bound, 3)",
        bound = paste(
            "the bound at the q and cutoff returned, unrounded:",
            "q^2 / p / um_const(cutoff, B, q / p), or q^2 / p /",
            "(2 cutoff - 1) for 'none'"
        ),
        error = "stabs' message, where it refused"
    ),
    values = list(cases = parameter_cases)
)

# stabs: complementary pairs with given folds ------------------------------

invisible(glmnet.control(fdev = 0, devmax = 1))
stabs_case <- function(id, name, q, cutoff, B, nlambda, seed) {
    d <- as_data(name)
    Z <- d$Z
    n <- nrow(Z)
    colnames(Z) <- paste0("V", seq_len(ncol(Z)))
    set.seed(seed)
    # Each pair: a permutation of the units (from 0); its first floor(n/2)
    # are the subsample, the rest its complement.
    perms <- t(replicate(B, sample.int(n) - 1L))
    half <- floor(n / 2)
    folds <- matrix(0, n, B)
    for (b in seq_len(B)) folds[perms[b, seq_len(half)] + 1L, b] <- 1
    args <- list(family = "cox", lambda.min.ratio = 1e-3,
                 nlambda = nlambda, thresh = 1e-30, maxit = 1e8)
    fit <- stabsel(Z, d$y, fitfun = glmnet.lasso, args.fitfun = args,
                   q = q, cutoff = cutoff, B = B, folds = folds,
                   sampling.type = "SS", assumption = "unimodal",
                   papply = lapply, verbose = FALSE)
    # Each subsample on its own, in the order pair 1, its complement,
    # pair 2, ...: what glmnet.lasso (pmax = q) selects and how many
    # penalties glmnet kept, and the non-zero coefficients along glmnet's
    # whole path without pmax (one row per penalty).
    each <- list()
    for (b in seq_len(B)) {
        for (inbag in list(folds[, b] == 1, folds[, b] == 0)) {
            lasso <- do.call(glmnet.lasso, c(list(x = Z[inbag, ],
                                                  y = d$y[inbag, ], q = q),
                                             args))
            full <- do.call(glmnet, c(list(x = Z[inbag, ], y = d$y[inbag, ]),
                                      args))
            stopifnot(length(full$lambda) == nlambda)
            each[[length(each) + 1]] <- list(
                selected = I(which(lasso$selected) - 1L),
                pmax_steps = ncol(lasso$path),
                path_nonzero = matrix_rows(t(as.matrix(full$beta) != 0) * 1L)
            )
        }
    }
    refs[[id]] <<- list(
        data = name,
        software = "R stabs",
        version = versions$stabs,
        call = sprintf(paste(
            "stabsel(x, y, fitfun = glmnet.lasso, args.fitfun =",
            "list(family = 'cox', lambda.min.ratio = 1e-3, nlambda = %d,",
            "thresh = 1e-30, maxit = 1e8), q = %d, cutoff = %s, B = %d,",
            "folds = folds, sampling.type = 'SS', assumption = 'unimodal')"
        ), nlambda, q, cutoff, B),
        settings = list(
            glmnet = versions$glmnet,
            glmnet_control = "fdev = 0, devmax = 1",
            permutations = paste(
                "one row per pair, the units from 0: the first floor(n/2)",
                "are the subsample (folds' column), the rest its complement"
            ),
            seed = seed
        ),
        values = list(
            permutations = matrix_rows(perms),
            frequencies = unname(fit$max),
            selected = I(unname(fit$selected) - 1L),
            phat = matrix_rows(fit$phat),
            q = fit$q,
            cutoff = fit$cutoff,
            PFER = fit$PFER,
            specifiedPFER = fit$specifiedPFER,
            subsamples = each
        )
    )
}
stabs_case("stabs_rossi", "rossi", q = 3, cutoff = 0.75, B = 10,
           nlambda = 20, seed = 1)
stabs_case("stabs_narrow", "narrow", q = 4, cutoff = 0.7, B = 10,
           nlambda = 30, seed = 2)
invisible(glmnet.control(factory = TRUE))

# glmnet: the adaptive lasso as penalty.factor -----------------------------

adaptive_case <- function(id, name, gamma, nlambda) {
    d <- as_data(name)
    Z <- d$Z
    n <- nrow(Z)
    p <- ncol(Z)
    initial <- coxph(d$y ~ Z, ties = "breslow",
                     control = coxph.control(eps = 1e-13, toler.chol = 1e-15,
                                           iter.max = 100))
    b <- unname(coef(initial))
    s <- apply(Z, 2, function(z) sqrt(mean((z - mean(z))^2)))
    pf <- 1 / abs(b * s)^gamma
    fit <- glmnet(Z, d$y, family = "cox", alpha = 1, nlambda = nlambda,
                  lambda.min.ratio = 1e-3, penalty.factor = pf,
                  thresh = 1e-30, maxit = 1e8)
    stopifnot(length(fit$lambda) == nlambda)
    refs[[id]] <<- list(
        data = name,
        software = "R glmnet",
        version = versions$glmnet,
        call = sprintf(paste(
            "glmnet(x, y, family = 'cox', alpha = 1, nlambda = %d,",
            "lambda.min.ratio = 1e-3, penalty.factor = 1 / abs(b * s)^%s,",
            "thresh = 1e-30, maxit = 1e8)"
        ), nlambda, gamma),
        settings = list(
            initial = paste(
                "b: coxph(y ~ x, ties = 'breslow',",
                "control = coxph.control(eps = 1e-13, toler.chol = 1e-15))"
            ),
            scale = "s: the standard deviations with divisor n",
            penalizer = "lambda * p / sum(pf): glmnet rescales pf to sum to p",
            survival = versions$survival
        ),
        values = list(
            gamma = gamma,
            initial = b,
            scale = s,
            penalty_factor = pf,
            lambda = fit$lambda,
            penalizer = fit$lambda * p / sum(pf),
            coefficients = matrix_rows(t(as.matrix(fit$beta)))
        )
    )
}
adaptive_case("adaptive_rossi", "rossi", gamma = 1, nlambda = 10)
adaptive_case("adaptive_rossi_gamma2", "rossi", gamma = 2, nlambda = 10)
adaptive_case("adaptive_narrow", "narrow", gamma = 1, nlambda = 12)

out <- list(
    generator = "scripts/reference/reference_r_screening_selection.R",
    R = versions$R,
    data = data_sets,
    references = refs
)
text <- toJSON(out, auto_unbox = TRUE, digits = I(17), na = "null",
               pretty = TRUE, null = "null")
writeLines(text, file.path(data_dir, "screening_selection_r.json"))
cat("wrote", file.path(data_dir, "screening_selection_r.json"), "\n")
