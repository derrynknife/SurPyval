import sys

sys.argv = ["x", "none", "170"]
from own import *
import surpyval.pymc as spm, pymc as pm, pytensor.tensor as pt
import surpyval.torch as spt, torch


def ev(v):
    return float(np.sum(v.eval()))


def report(name, f):
    for kind in "LRS":
        a, b, Z, e = data(kind)
        o = []
        for q in (a, b):
            try:
                o.append(f(q, Z, e))
            except Exception as ex:
                o.append(short(ex))
        if any(isinstance(v, str) for v in o):
            print(
                name, kind, "both: " + o[0] if o[0] == o[1] else o, flush=True
            )
        else:
            print(
                name,
                kind,
                "holds" if np.allclose(o[0], o[1], rtol=1e-9) else "DIFFERS",
                o[0],
                o[1],
                flush=True,
            )


W = dict(alpha=9.0, beta=1.7)
SD = {
    n: p
    for n, p in dict(
        Weibull=(9.0, 1.7),
        LogNormal=(2.0, 0.6),
        Exponential=(0.11,),
        Gamma=(2.0, 0.25),
        LogLogistic=(8.0, 2.5),
        Gumbel=(9.0, 3.0),
        Normal=(8.0, 4.0),
        Logistic=(8.0, 2.0),
        Rayleigh=(7.0,),
        Gompertz=(0.05, 0.1),
        ExpoWeibull=(9.0, 1.7, 1.1),
    ).items()
    if hasattr(sp, n)
}
for n, p in SD.items():
    F = getattr(sp, n)
    k = dict(zip(F.parameter_names, p))
    report(
        "pymc.log_likelihood " + n,
        lambda q, Z, e: ev(
            spm.log_likelihood(
                F, **{a: pt.as_tensor_variable(v) for a, v in k.items()}, **q
            )
        ),
    )
    report(
        "torch.nll " + n,
        lambda q, Z, e: float(
            spt.nll(
                F,
                spt.targets(**q),
                {
                    a: torch.tensor(v, dtype=torch.float64)
                    for a, v in k.items()
                },
                reduction="sum",
            )
        ),
    )
    if n in ("Weibull", "LogNormal"):
        report(
            "reference SurpyvalData " + n,
            lambda q, Z, e: -float(
                F._log_likelihood(sp.SurpyvalData(**q), *p, 0, 0, 1)
            ),
        )
        report(
            "pymc.mixture_log_likelihood " + n,
            lambda q, Z, e: ev(
                spm.mixture_log_likelihood(
                    F,
                    weights=pt.as_tensor_variable([0.4, 0.6]),
                    **{
                        a: pt.as_tensor_variable([v, v * 1.4])
                        for a, v in k.items()
                    },
                    **q,
                )
            ),
        )
        report(
            "torch.nll mixture " + n,
            lambda q, Z, e: float(
                spt.nll(
                    F,
                    spt.targets(**q),
                    {
                        a: torch.tensor(
                            [[v, v * 1.4]] * len(Z), dtype=torch.float64
                        )
                        for a, v in k.items()
                    },
                    mixture=torch.zeros(len(Z), 2, dtype=torch.float64),
                    reduction="sum",
                )
            ),
        )


def cens(q, Z, e):
    with pm.Model() as m:
        spm.censored_likelihood(sp.Weibull, **W, name="t", **q)
    return ev(m.potentials[0])


report("pymc.censored_likelihood", cens)


def pooled(q, Z, e):
    with pm.Model() as m:
        spm.pooled_likelihood(
            sp.Weibull,
            group=np.where(Z[:, 0] > 0, "u", "v"),
            pool={"alpha": (np.log(9.0), 1.0)},
            shared={"beta": pt.as_tensor_variable(1.7)},
            **q,
        )
        f = m.compile_logp()
    return float(
        f({k: np.zeros_like(v) + 0.3 for k, v in m.initial_point().items()})
    )


report("pymc.pooled_likelihood", pooled)


def mixl(q, Z, e):
    with pm.Model() as m:
        spm.mixture_likelihood(
            sp.Weibull,
            weights=pt.as_tensor_variable([0.4, 0.6]),
            alpha=pt.as_tensor_variable([5.0, 12.0]),
            beta=pt.as_tensor_variable([1.5, 2.0]),
            **q,
        )
    return float(sum(ev(p) for p in m.potentials))


report("pymc.mixture_likelihood", mixl)
print("REGRESSION", list(spm.REGRESSION)[:12])
for n in list(spm.REGRESSION)[:40]:
    if not hasattr(sp, str(n)):
        continue
    F = getattr(sp, str(n))
    a, b, Z, e = data("L")
    try:
        m = F.fit(Z=Z, **a)
        k = dict(zip(m.parameter_names, np.ravel(m.params)))
    except Exception as ex:
        print(n, short(ex))
        continue
    report(
        "pymc.log_likelihood " + str(n),
        lambda q, Z, e: ev(
            spm.log_likelihood(
                F,
                Z=Z,
                **{u: pt.as_tensor_variable(float(v)) for u, v in k.items()},
                **q,
            )
        ),
    )
report(
    "torch.cox_nll",
    lambda q, Z, e: float(
        spt.cox_nll(
            torch.tensor(Z[:, 0] * 0.3),
            spt.targets(**q),
            ties="breslow",
            reduction="sum",
        )
    ),
)
report(
    "torch.discrete_time_nll",
    lambda q, Z, e: float(
        spt.discrete_time_nll(
            torch.zeros(len(Z), 40, dtype=torch.float64),
            np.ceil(q["x"]).astype(int),
            **{k: v for k, v in q.items() if k != "x"},
            reduction="sum",
        )
    ),
)
y = spt.targets(**data("L")[0])
d = spt.to_surpyval if hasattr(spt, "to_surpyval") else None
print(
    [
        (f, getattr(y, f)[:3].tolist())
        for f in ("xl", "xr", "c", "tl", "tr")
        if hasattr(y, f)
    ]
)
