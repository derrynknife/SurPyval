"""Misclassified states: the search with several starts against the one of
release 0.35 (a start, scoring to its end) and against random starts.
Arguments: seed, seconds, regime."""

import sys, time

src = open("research/best_answer/multistate/hidden_policies.py").read()
argv = list(sys.argv)
sys.argv = argv[:4] + ["/dev/null"]
exec(src[: src.index("while time.time() - t0 < secs:")])
old = lambda lik, th: real(lik, th)
rows = []
while time.time() - t0 < secs:
    k += 1
    units = int(rng.choice([15, 30, 60]))
    q = rng.uniform(0.05, 0.5, 4)
    Q = np.array(
        [[-q[0] - q[1], q[0], q[1]], [q[2], -q[2] - q[3], q[3]], [0, 0, 0.0]]
    )
    e = rng.uniform(0.02, 0.35, 2)
    E = np.array([[1 - e[0], e[0], 0], [e[1], 1 - e[1], 0], [0, 0, 1.0]])
    pi = {
        "second": np.array([0, 1.0, 0]),
        "first": np.array([1.0, 0, 0]),
        "mixed": np.r_[rng.dirichlet([1, 1]), 0],
    }[regime]
    x, s, i, _ = simulate(
        rng, units, Q, E, pi, ST, exact="dead" if rng.random() < 0.5 else None
    )
    kept.clear()

    def catch2(lik, th0, others):
        kept.update(lik=lik, th0=np.array(th0), others=others)
        raise Stop

    panel._searched = catch2
    try:
        M.fit(
            x,
            s,
            i,
            transitions=TR,
            misclassification=[("healthy", "ill"), ("ill", "healthy")],
            initial_probabilities=None if regime == "first" else "estimate",
        )
    except Stop:
        pass
    except ValueError:
        continue
    lik, th0 = kept["lik"], kept["th0"]
    own = np.random.default_rng([seed, k])
    P = lik.engine.layout.P
    c = calls[0]
    a = lik.fun(old(lik, th0))
    ca = calls[0] - c
    c = calls[0]
    b = lik.fun(real(lik, th0, kept["others"]))
    cb = calls[0] - c
    r = min(
        (
            lik.fun(
                real(
                    lik,
                    np.r_[
                        th0[:P] + own.normal(0, 1.5, P),
                        own.normal(0, 2, th0.size - P),
                    ],
                    (),
                )
            )
            if False
            else lik.fun(
                np.asarray(
                    preconditioned_bfgs(
                        lik.fun,
                        panel._scoring(
                            lik,
                            np.r_[
                                th0[:P] + own.normal(0, 1.5, P),
                                own.normal(0, 2, th0.size - P),
                            ],
                            10,
                        )[0],
                        jac=lik.jac,
                        floor=1.0,
                        obj_scale=lik.n_obs,
                    ).x
                )
            )
        )
        for _ in range(4)
    )
    if b > a + 1e-6:
        print(
            "LOWER",
            k,
            b - a,
            real(lik, th0, kept["others"]).round(2),
            old(lik, th0).round(2),
        )
    rows.append((a, b, r, ca, cb))
v = np.array(rows)
best = v[:, :3].min(1)
print(
    regime,
    "fits",
    len(v),
    "old short",
    int(np.sum(v[:, 0] > best + 0.1)),
    "new short",
    int(np.sum(v[:, 1] > best + 0.1)),
    "new lower than old by 1e-6",
    int(np.sum(v[:, 1] > v[:, 0] + 1e-6)),
    "worst",
    np.max(v[:, 1] - v[:, 0]).round(4),
    "calls",
    v[:, 3].mean().round(),
    v[:, 4].mean().round(),
)
