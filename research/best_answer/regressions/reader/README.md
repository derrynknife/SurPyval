# A second look at the wedges far out

`arc_falls.py SEED`: where `Problem._never_rises` says that the ceiling falls
along the rays beyond an arc, is it so further out? At e435578f3 it is wrong for
the odds with the largest-value law in about 6 of 1,000.

`halved_weight.patch`: the weight halved for a steep side below 0 was kept for
the side above it. With this patch none is wrong.

`whole_covers.py SEED FILE`: whole proofs with the rule as it is and as in FILE,
a patched copy of `_baseline_cover.py`.
