exec(open("../own.py").read().split("d=sp.SurpyvalData")[0])
d = sp.SurpyvalData(
    np.array([4, 5, 24.001]),
    np.array([0, 0, 0]),
    t=np.column_stack([[-np.inf, -np.inf, 24.0], [np.inf] * 3]),
)
d.add_covariates(np.zeros((3, 1)))
run(
    "own regression, no hf, exact late row",
    lambda: regression_neg_ll(M(), d, 5.0, 0.6),
)
