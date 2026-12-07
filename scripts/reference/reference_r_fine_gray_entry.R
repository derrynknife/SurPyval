# Reference results from R for Fine-Gray regression with delayed entry
# (left truncation): FineGray.fit(..., tl=), the subdistribution risk sets
# weighted by the censoring and the entry distributions (Geskus 2011,
# Biometrics 67).
#
# Writes surpyval/tests/reference/data/r_fine_gray_entry.json, with the
# software, its version, the exact call and the settings of each entry, as
# reference_r.R does. Generated with R 4.3.3, survival 3.5.8, mstate 0.3.3
# and cmprsk 2.2.11.
#
#     Rscript scripts/reference/reference_r_fine_gray_entry.R
#
# Run make_fixtures.py first. Needs survival, mstate, cmprsk and jsonlite.
# Re-running reproduces the file byte for byte.
#
# The data are the two stored fixtures of reference_r_competing_entry.R,
# with its entry times:
#
# * pbc (cause 1 transplant, 2 death, 0 censored): tl = round(years *
#   (row %% 4) / 5, 2), covariates age, log_bili and female. No entry
#   equals a time. One censoring time equals a death time;
#
# * competing (seeded synthetic, integer times with ties; cause 0
#   censored): tl = x * (row %% 3) / 4, covariates z and group. Entries,
#   events and censorings share times.
#
# The method: survival::finegray(Surv(tl, x, factor(cause)) ~ ., id = id,
# etype = k) builds the counting-process data with the weights G(t-) H(t-)
# / (G(x-) H(x-)), and coxph(Surv(fgstart, fgstop, fgstatus) ~ ., weights
# = fgwt, ties = "breslow") fits them. Stored for each: the coefficients;
# their model-based standard errors (the inverse information, weights
# taken as known, coxph's naive.var: SurPyval's
# standard_errors(robust = False)); the robust
# standard errors of coxph with cluster(id), which is the sandwich with
# the weights held fixed (it has no term for the estimated G and H, so it
# is SurPyval's sandwich without those terms, not its covariance()); the
# partial log-likelihood; the baseline cumulative subdistribution hazard
# at Z = 0; and the cumulative incidence 1 - survfit(fit, newdata)$surv.
#
# Ties. finegray orders an event before a censoring at the same time when
# it estimates G (the event is not at risk of that censoring);
# cmprsk::crr, which SurPyval's FineGray follows without delayed entry,
# keeps the event at risk. So the two R packages already differ on tied
# data without entry: the entry "competing_noentry" stores both. SurPyval
# keeps crr's rule with delayed entry (entries all before the first time
# must give the fit without them), so on pbc it is compared after the one
# tied censoring is moved after its death (the test does that; R's answer
# is the same either way), and on competing through the same weights
# written out with finegray's rule.
#
# mstate::crprep. Its truncation weights are read from
# summary(survfit(Surv(-Tstop, -(Tstart + 2 * prec), 1)), times = -t),
# which in survival 3.5.8 returns the first step's value, not 1, for a
# time before the first one (a competing failure after the last entry
# time). The entry "pbc_crprep" stores the coefficients of crprep as
# installed, that lookup for the times past the last entry beside the
# value of the step function, and the coefficients with crprep's own two
# survfit curves read as step functions. crprep moves a censoring later
# by prec = 2.2e-13 to put it after an event at the same time; survfit's
# timefix now reads the two as tied again, and its Kaplan-Meier of the
# censoring then keeps the event at risk: crr's rule. So those
# coefficients are SurPyval's on pbc as it is.

suppressPackageStartupMessages({
    library(survival)
    library(mstate)
    library(cmprsk)
    library(jsonlite)
})

data_dir <- file.path("surpyval", "tests", "reference", "data")
if (!file.exists(file.path(data_dir, "fixtures.json"))) {
    stop("Run from the repository root (fixtures.json not found)")
}
fx <- fromJSON(file.path(data_dir, "fixtures.json"))
fixture <- function(name) as.data.frame(fx[[name]]$columns)

pbc_d <- fixture("pbc")
pbc_d$row <- seq_len(nrow(pbc_d))
pbc_d$id <- pbc_d$row
pbc_d$rid <- pbc_d$row
pbc_d$x <- pbc_d$years
pbc_d$tl <- round(pbc_d$years * (pbc_d$row %% 4) / 5, 2)
pbc_d$ev <- factor(pbc_d$cause, 0:2)
pbc_d$drug2 <- pbc_d$drug

competing_d <- fixture("competing")
competing_d$row <- seq_len(nrow(competing_d))
competing_d$id <- competing_d$row
competing_d$rid <- competing_d$row
competing_d$tl <- competing_d$x * (competing_d$row %% 3) / 4
competing_d$ev <- factor(competing_d$cause, 0:2)

# pbc with each row repeated 1 + (row %% 2) times, each copy a unit
reps <- rep(pbc_d$row, 1 + pbc_d$row %% 2)
pbc_rep <- pbc_d[reps, ]
pbc_rep$id <- seq_len(nrow(pbc_rep))
pbc_rep$rid <- pbc_rep$id

env <- environment()
refs <- list()

entry <- function(fixture, software, call, settings, values) list(
    fixture = fixture,
    software = software,
    version = paste0(
        "survival ", packageVersion("survival"),
        ", mstate ", packageVersion("mstate"),
        ", cmprsk ", packageVersion("cmprsk")
    ),
    call = call,
    settings = settings,
    values = values
)

# finegray's data, and the weighted Cox fit of them
fg_data <- function(data_name, covs, k, extra = "") {
    call <- sprintf(
        "finegray(Surv(tl, x, ev) ~ %s + rid%s, data = %s, id = id, etype = '%d')",
        covs, extra, data_name, k
    )
    list(call = call, data = eval(parse(text = call), envir = env))
}

fine_gray <- function(id, fixture, data_name, covs, k, rule, nd, times,
                      strata = NULL) {
    built <- fg_data(
        data_name, covs, k,
        if (is.null(strata)) "" else sprintf(" + %s2 + strata(%s)",
                                               strata, strata)
    )
    fgd <- built$data
    rhs <- if (is.null(strata)) covs else
        sprintf("%s + strata(%s2)", covs, strata)
    fit_call <- sprintf(
        "coxph(Surv(fgstart, fgstop, fgstatus) ~ %s, weights = fgwt, data = fgd, ties = 'breslow')",
        rhs
    )
    fit <- eval(parse(text = fit_call))
    robust <- eval(parse(text = sub("~ ", "~ cluster(rid) + ", fit_call)))
    stopifnot(max(abs(coef(fit) - coef(robust))) < 1e-12)
    values <- list(
        coef = unname(coef(fit)),
        se_model = unname(sqrt(diag(robust$naive.var))),
        se_fixed_weights = unname(sqrt(diag(vcov(robust)))),
        loglik = unname(fit$loglik[2]),
        max_weight = max(fgd$fgwt)
    )
    if (is.null(strata)) {
        bh <- basehaz(fit, centered = FALSE)
        values$time <- unname(bh$time)
        values$cumhaz <- unname(bh$hazard)
        values$times <- times
        for (j in seq_len(nrow(nd))) {
            s <- summary(survfit(fit, newdata = nd[j, , drop = FALSE]),
                         times = times, extend = TRUE)
            values[[sprintf("cif_row%d", j)]] <- 1 - unname(s$surv)
        }
    }
    refs[[id]] <<- entry(
        fixture, "R survival",
        paste(built$call, fit_call, sep = "; "),
        list(cause = k, ties = "breslow", entry = rule,
             newdata = as.list(nd),
             se_fixed_weights = "the same coxph with + cluster(rid)",
             prediction = "1 - summary(survfit(fit, newdata = nd[j, ]), times = times, extend = TRUE)$surv"),
        values
    )
    invisible(fit)
}

pbc_rule <- "tl = round(years * (row %% 4) / 5, 2), row from 1"
pbc_covs <- "age + log_bili + female"
pbc_nd <- data.frame(age = c(45, 60), log_bili = c(0, 1.5),
                     female = c(1, 0))
pbc_times <- c(1, 2, 4, 6, 8, 10)
for (k in 1:2) {
    fine_gray(sprintf("pbc_cause%d", k), "pbc", "pbc_d", pbc_covs, k,
              pbc_rule, pbc_nd, pbc_times)
}
fine_gray("pbc_counts_cause2", "pbc", "pbc_rep", pbc_covs, 2,
          paste(pbc_rule, "each row repeated 1 + (row %% 2) times",
                sep = "; "),
          pbc_nd, pbc_times)
fine_gray("pbc_strata_cause2", "pbc", "pbc_d", "age + log_bili", 2,
          paste(pbc_rule, "strata(drug): G and H within each", sep = "; "),
          pbc_nd, pbc_times, strata = "drug")

competing_rule <- "tl = x * (row %% 3) / 4, row from 1"
competing_nd <- data.frame(z = c(0, 1), group = c(0, 1))
for (k in 1:2) {
    fine_gray(sprintf("competing_cause%d", k), "competing", "competing_d",
              "z + group", k, competing_rule, competing_nd,
              c(1, 2, 3, 5, 8))
}

# Without entry, on the tied data: finegray and crr differ
noentry <- finegray(Surv(x, ev) ~ z + group, data = competing_d,
                    etype = "1")
fit_fg <- coxph(Surv(fgstart, fgstop, fgstatus) ~ z + group,
                weights = fgwt, data = noentry, ties = "breslow")
fit_crr <- crr(competing_d$x, competing_d$cause,
               as.matrix(competing_d[, c("z", "group")]),
               failcode = 1, cencode = 0)
refs[["competing_noentry"]] <- entry(
    "competing", "R survival, cmprsk",
    "finegray(Surv(x, ev) ~ z + group, etype = '1') and coxph on it; crr(x, cause, cbind(z, group), failcode = 1, cencode = 0)",
    list(cause = 1, entry = "none"),
    list(coef_finegray = unname(coef(fit_fg)),
         coef_crr = unname(fit_crr$coef))
)

# mstate::crprep on pbc, cause 2
prec <- .Machine$double.eps * 1000
cp <- crprep("x", "cause", data = pbc_d, trans = 2, cens = 0,
             Tstart = "tl", id = "id",
             keep = c("age", "log_bili", "female"), shorten = FALSE)
fit_cp <- coxph(Surv(Tstart, Tstop, status == 2) ~ age + log_bili + female,
                weights = weight.cens * weight.trunc, data = cp,
                ties = "breslow")
# crprep's own curves, read as step functions
surv_cens <- survfit(Surv(pbc_d$tl, pbc_d$x + ifelse(pbc_d$cause == 0,
                                                      prec, 0),
                          pbc_d$cause == 0) ~ 1)
surv_trunc <- survfit(Surv(-pbc_d$x, -(pbc_d$tl + 2 * prec),
                           rep(1, nrow(pbc_d))) ~ 1)
G_left <- function(t) stepfun(surv_cens$time, c(1, surv_cens$surv))(t - prec)
H_left <- function(t) stepfun(surv_trunc$time, c(1, surv_trunc$surv))(-t)
first <- !duplicated(cp$id)
own <- cp$Tstop[first][match(cp$id, cp$id[first])]
cp$weight.step <- G_left(cp$Tstop) * H_left(cp$Tstop) /
    (G_left(own) * H_left(own))
cp$weight.step[cp$Tstop == own] <- 1
fit_step <- coxph(Surv(Tstart, Tstop, status == 2) ~ age + log_bili +
                      female, weights = weight.step, data = cp,
                  ties = "breslow")
late <- c(max(pbc_d$tl) + 0.5, max(pbc_d$x))
refs[["pbc_crprep"]] <- entry(
    "pbc", "R mstate",
    "crprep('x', 'cause', data = pbc_d, trans = 2, cens = 0, Tstart = 'tl', id = 'id', keep = ..., shorten = FALSE); coxph(Surv(Tstart, Tstop, status == 2) ~ age + log_bili + female, weights = weight.cens * weight.trunc, ties = 'breslow')",
    list(cause = 2, ties = "breslow", entry = pbc_rule,
         coef_step = "the same data with the weights from crprep's two survfit curves read by stepfun",
         lookup = "summary(surv.trunc, times = -t)$surv and the step function at two times after the last entry, where H(t-) is 1"),
    list(coef_installed = unname(coef(fit_cp)),
         coef_step = unname(coef(fit_step)),
         lookup_times = late,
         lookup_summary = summary(surv_trunc, times = -late)$surv,
         lookup_step = H_left(late))
)

out <- list(
    generator = "scripts/reference/reference_r_fine_gray_entry.R",
    R = R.version.string,
    references = refs
)
text <- toJSON(out, auto_unbox = TRUE, digits = NA, na = "null",
               pretty = TRUE, null = "null")
writeLines(text, file.path(data_dir, "r_fine_gray_entry.json"))
cat("wrote", file.path(data_dir, "r_fine_gray_entry.json"), "\n")
