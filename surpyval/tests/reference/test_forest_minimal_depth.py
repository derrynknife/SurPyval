"""Minimal depth and its selection threshold against R's randomForestSRC.

Forests are random, so the forests are not regrown here: four forests
grown by ``randomForestSRC`` (veteran, pbc, covariates with no effect,
and small samples where 6 of the 50 trees cannot split) are stored tree
by tree, and SurPyval's routines are run on those
same trees (``scripts/reference/reference_r_forest_minimal_depth.R``).
Each tree's minimal depths are whole numbers, so they must agree exactly;
the thresholds are the same formula in floating point (randomForestSRC
through ``exp`` and ``log``), stored to 15 significant digits, so they
must agree to 1e-13, and they are also checked against the exact value
in rational arithmetic.

randomForestSRC's default threshold (``conservative = FALSE``) is the
mean over the trees of each tree's null mean, SurPyval's, but lowered by
0.5 where that stays above the null mean of the tree-averaged counts; in
these forests it is not lowered, so the two agree. See ``DECISIONS.md``
for that rule and ``<=`` against ``<``.

A tree with no split (a stump, its root a leaf) has no minimal depth for
any covariate. Both packages leave it out of the mean minimal depth
(randomForestSRC's ``max.subtree`` does, and SurPyval's mean must agree
with it on the "stumps" forest). SurPyval leaves it out of the threshold
too, so the threshold is the null mean of the statistic as averaged;
randomForestSRC's threshold counts a stump as a tree with one split
(``nodes.at.depth``'s root of 1, null mean ``1 - 1/p``), which the test
checks so that the difference is known, not compared away.
"""

import json
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from surpyval.ml.forest.readouts import (
    _split_nodes_by_depth,
    minimal_depth,
    minimal_depth_threshold,
    null_minimal_depth_mean,
    tree_minimal_depths,
)

REF = Path(__file__).parent / "data" / "forest_minimal_depth_r.json"
FORESTS = ("veteran", "pbc", "noise", "stumps")


def _tree(parm_ids):
    """A tree from randomForestSRC's pre-order split variables (0 a leaf,
    else the 1-based variable), as SurPyval's nodes."""
    it = iter(parm_ids)

    def node():
        parm = next(it)
        if parm == 0:
            return SimpleNamespace()
        left = node()
        right = node()
        return SimpleNamespace(
            split_feature_index=parm - 1, left_child=left, right_child=right
        )

    root = node()
    assert next(it, None) is None
    return SimpleNamespace(_root=root)


@pytest.fixture(scope="module", params=FORESTS)
def case(request):
    ref = json.loads(REF.read_text())["references"][request.param]
    model = SimpleNamespace(
        trees=[_tree(t) for t in ref["trees"]],
        feature_labels=list(ref["xvar_names"]),
    )
    return ref, model


def _split(ref):
    """Whether each tree splits (randomForestSRC's stumps left out)."""
    split = np.ones(len(ref["trees"]), dtype=bool)
    split[ref["stumps"]] = False
    return split


def test_minimal_depth_of_each_tree_is_randomforestsrc(case):
    ref, model = case
    split = _split(ref)
    depths, used = tree_minimal_depths(model)
    order = np.asarray(ref["order"], dtype=float)
    np.testing.assert_array_equal(depths[split], order[split])
    # a stump has no minimal depth in randomForestSRC (NA) and splits on
    # nothing in SurPyval, which leaves it out of the mean below
    assert np.isnan(order[~split]).all()
    assert not used[~split].any()
    out = minimal_depth(model)
    np.testing.assert_allclose(
        out["minimal_depth"], ref["mean_order"], rtol=1e-13
    )


def test_split_nodes_by_depth_are_randomforestsrc(case):
    ref, model = case
    for tree, l in zip(model.trees, ref["nodes_at_depth"]):
        split_nodes, deepest = _split_nodes_by_depth(tree._root)
        assert split_nodes == l
        assert deepest == len(l)


def test_threshold_is_randomforestsrc(case):
    ref, model = case
    p = len(model.feature_labels)
    split = _split(ref)
    trees = [t for t, s in zip(model.trees, split) if s]
    first_moment = np.asarray(ref["first_moment"])
    ours = [
        float(null_minimal_depth_mean(*_split_nodes_by_depth(t._root), p))
        for t in trees
    ]
    np.testing.assert_allclose(ours, first_moment[split], rtol=1e-13)
    # randomForestSRC counts a stump as a tree with one split
    np.testing.assert_allclose(first_moment[~split], 1 - 1 / p, rtol=1e-13)
    exact = sum(
        null_minimal_depth_mean(*_split_nodes_by_depth(t._root), Fraction(p))
        for t in trees
    ) / len(trees)
    threshold = minimal_depth_threshold(model)
    assert threshold == pytest.approx(float(exact), rel=1e-14)
    assert threshold == pytest.approx(first_moment[split].mean(), rel=1e-13)
    assert ref["threshold_lib"] == pytest.approx(
        first_moment.mean(), rel=1e-13
    )
    # randomForestSRC's default is not lowered by 0.5 in these forests
    assert ref["threshold_lib"] - 0.5 <= ref["threshold_con"]
    assert ref["threshold"] == pytest.approx(ref["threshold_lib"], rel=1e-13)
    if split.all():
        assert threshold == pytest.approx(ref["threshold"], rel=1e-13)
    out = minimal_depth(model)
    mean = np.asarray(ref["mean_order"])
    np.testing.assert_array_equal(out["selected"], mean < threshold)
