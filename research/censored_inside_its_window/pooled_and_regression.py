import sys

sys.argv = ["x", "none", "170"]
exec(
    open("samplers.py")
    .read()
    .split("SD={")[0]
    .split("import sys; ")[1]
    .split("\n", 1)[1]
)
import surpyval as sp


def pooled(q, Z, e):
    with pm.Model() as m:
        b = pm.LogNormal("beta", mu=0.5, sigma=0.5)
        spm.pooled_likelihood(
            sp.Weibull,
            group=np.where(Z[:, 0] > 0, "u", "v"),
            pool={"alpha": (np.log(9.0), 1.0)},
            shared={"beta": b},
            **q,
        )
        f = m.compile_logp()
    return float(
        f({k: np.zeros_like(v) + 0.3 for k, v in m.initial_point().items()})
    )


report("pymc.pooled_likelihood", pooled)
for F in (sp.WeibullPH, sp.WeibullAFT, sp.ExponentialPH, sp.LogNormalAFT):
    a, b, Z, e = data("L")
    k = dict(
        zip(F.fit(Z=Z, **a).parameter_names, np.ravel(F.fit(Z=Z, **a).params))
    )

    def f(q, Z, e):
        kk = {
            u: pt.as_tensor_variable(float(v))
            for u, v in k.items()
            if not u.startswith("beta_")
        }
        co = [float(v) for u, v in k.items() if u.startswith("beta_")]
        return ev(
            spm.log_likelihood(
                F,
                Z=Z,
                **kk,
                **({"coefficients": pt.as_tensor_variable(co)} if co else {}),
                **q,
            )
        )

    print(k)
    report("pymc regression " + repr(F)[:30], f)
