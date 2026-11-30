# Reference results from R's randomForestSRC for the minimal depth of a
# random survival forest's covariates and its selection threshold
# (RandomSurvivalForest.minimal_depth and minimal_depth_threshold).
#
# Writes surpyval/tests/reference/data/forest_minimal_depth_r.json, which
# surpyval/tests/reference/test_forest_minimal_depth.py reads.
#
#     Rscript scripts/reference/reference_r_forest_minimal_depth.R
#
# Run from the repository root. Needs randomForestSRC and jsonlite (first
# run with R 4.3.3, randomForestSRC 3.10.0).
#
# Forests are random, so the forests are not regrown in Python: each
# tree's structure is stored (its split variables in randomForestSRC's
# pre-order, nativeArray$parmID: 0 a leaf, else the 1-based index of the
# variable split on, left subtree before right) and SurPyval's own routines
# are run on those same trees. Stored from max.subtree():
#
# * order: each tree's first-order minimal depth of each variable
#   (max.order = 0), a variable the tree never splits on at the tree's
#   depth;
# * mean_order: their mean over the trees (max.order = 1, order[, 1]);
# * nodes_at_depth: per tree, the split nodes at depths 0, 1, ... (the
#   l_d of Ishwaran et al. 2010, nodes.at.depth with the root's 1 on top);
# * first_moment: per tree, the mean of the null minimal-depth
#   distribution (parseDepthOrder(., 0)), and threshold_lib, their mean
#   over the trees;
# * threshold_con: the mean of the null distribution of the tree-averaged
#   l_d (parseDepthOrder(., 1), what conservative = TRUE reports);
# * threshold: max.subtree's default (conservative = FALSE) threshold,
#   threshold_lib - 0.5 where that is above threshold_con, threshold_lib
#   otherwise.
#
# The forests (each grown with a fixed seed):
#
# * veteran: randomForestSRC's veteran data, 6 variables, ntree = 50,
#   nodesize = 5;
# * pbc: randomForestSRC's pbc data, complete cases, 17 variables,
#   ntree = 50, nodesize = 15, mtry = 3;
# * noise: 300 units, 10 uniform covariates with no effect, exponential
#   lives censored at an exponential time, ntree = 50, nodesize = 10.

suppressPackageStartupMessages({
    library(randomForestSRC)
    library(jsonlite)
})

out_path <- file.path("surpyval", "tests", "reference", "data",
                      "forest_minimal_depth_r.json")
if (!dir.exists(dirname(out_path))) stop("Run from the repository root")

parse_depth_order <- getFromNamespace("parseDepthOrder", "randomForestSRC")

one <- function(fit, call) {
    na <- fit$forest$nativeArray
    trees <- lapply(sort(unique(na$treeID)), function(b) {
        as.integer(na$parmID[na$treeID == b])
    })
    if (any(vapply(trees, function(t) t[1] == 0, logical(1)))) {
        stop("a tree is a stump: max.subtree leaves stumps out")
    }
    m0 <- max.subtree(fit, max.order = 0)
    m1 <- max.subtree(fit, max.order = 1)
    # max.subtree's result drops its "mean" and "terminal" entries, which
    # parseDepthOrder reads only for p (the number of variables) and the
    # number of trees
    m0$terminal <- m1$terminal <- rep(0, length(trees))
    m1$mean <- rep(0, length(fit$xvar.names))
    nodes <- rbind(1, m0$nodes.at.depth)
    nodes_at_depth <- lapply(seq_len(ncol(nodes)), function(b) {
        l <- nodes[, b]
        as.integer(l[seq_len(sum(l > 0, na.rm = TRUE))])
    })
    lib <- parse_depth_order(m0, 0)$first.moment
    list(
        software = "R randomForestSRC",
        version = as.character(packageVersion("randomForestSRC")),
        call = call,
        xvar_names = fit$xvar.names,
        trees = trees,
        order = unname(t(m0$order)),
        mean_order = unname(m1$order[, 1]),
        nodes_at_depth = nodes_at_depth,
        first_moment = lib,
        threshold_lib = mean(lib),
        threshold_con = parse_depth_order(m1, 1)$first.moment,
        threshold = m0$threshold
    )
}

data(veteran, package = "randomForestSRC")
data(pbc, package = "randomForestSRC")
pbc <- na.omit(pbc)

set.seed(20261130)
n <- 300
noise <- as.data.frame(matrix(runif(n * 10), n, 10))
life <- rexp(n, 0.1)
cens <- rexp(n, 0.05)
noise$time <- pmin(life, cens)
noise$status <- as.integer(life <= cens)

refs <- list(
    veteran = one(
        rfsrc(Surv(time, status) ~ ., data = veteran, ntree = 50,
              nodesize = 5, seed = -11),
        "rfsrc(Surv(time, status) ~ ., data = veteran, ntree = 50, nodesize = 5, seed = -11)"
    ),
    pbc = one(
        rfsrc(Surv(days, status) ~ ., data = pbc, ntree = 50,
              nodesize = 15, mtry = 3, seed = -12),
        "rfsrc(Surv(days, status) ~ ., data = na.omit(pbc), ntree = 50, nodesize = 15, mtry = 3, seed = -12)"
    ),
    noise = one(
        rfsrc(Surv(time, status) ~ ., data = noise, ntree = 50,
              nodesize = 10, seed = -13),
        "rfsrc(Surv(time, status) ~ ., data = noise, ntree = 50, nodesize = 10, seed = -13)"
    )
)

out <- list(
    generator = "scripts/reference/reference_r_forest_minimal_depth.R",
    r_version = paste(R.version$major, R.version$minor, sep = "."),
    references = refs
)
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, pretty = TRUE),
           out_path)
cat("wrote", out_path, "\n")
