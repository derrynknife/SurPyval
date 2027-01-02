"""ParametricPanelMultiState: where the search ends from today's start, from
fits to the moves put half way between visits, and from random ones.
Arguments: seed, seconds, clock."""

import sys, time, warnings
import numpy as np
from surpyval import (
    ParametricPanelMultiState as PP,
    Weibull,
    LogNormal,
    Exponential,
)
from surpyval.multistate import (
    parametric_panel as pp,
    _panel_likelihood as pl,
    _constant_rates,
)
from surpyval.utils.no_maximum import (
    NoFiniteMaximumError,
    fit_anyway,
    quiet_maximum_warnings,
)

warnings.simplefilter("ignore")
seed, secs, clock = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
rng = np.random.default_rng([seed, len(clock)])
t0 = time.time()
rows = []
k = -1
real = PP._search.__func__
kept = {}


class Stop(Exception):
    pass


def catch(cls, pdata, fitters, clock, models, *a):
    kept.update(pdata=pdata, fitters=fitters, models=models)
    raise Stop


SH = {
    "chain": ("ab", "bc"),
    "ill": ("ab", "ac", "bc"),
    "star": ("ab", "ac"),
    "long": ("ab", "bc", "cd"),
}
while time.time() - t0 < secs:
    k += 1
    shape = list(SH)[int(rng.integers(4))]
    tr = SH[shape]
    units = int(rng.choice([12, 25, 40]))
    par = {p: (rng.uniform(2, 8), rng.uniform(0.6, 3)) for p in tr}
    x, s, i = [], [], []
    for u in range(units):
        t, now, path = 0.0, "a", []
        while True:
            outs = [p for p in tr if p[0] == now]
            if not outs:
                break
            base = t if clock == "forward" else 0.0
            d = [
                par[p][0]
                * ((base / par[p][0]) ** par[p][1] + rng.exponential())
                ** (1 / par[p][1])
                - base
                for p in outs
            ]
            j = int(np.argmin(d))
            t += d[j]
            now = outs[j][1]
            path.append((t, now))
        v = 0.0
        end = rng.uniform(4, 12)
        while v < end:
            st = ([("", "a")] + path)[sum(q[0] <= v for q in path)][1]
            x.append(v)
            s.append(st)
            i.append(u)
            v += rng.uniform(0.5, 2.5)
    dist = [Weibull, LogNormal][int(rng.integers(2))]
    PP._search = classmethod(catch)
    try:
        PP.fit(x, s, i, transitions=list(tr), dist=dist, clock=clock)
    except Stop:
        pass
    except (ValueError, NoFiniteMaximumError):
        continue
    finally:
        PP._search = classmethod(real)
    pd, f = kept["pdata"], kept["fitters"]
    starts = {"today": kept["models"]}
    try:
        with fit_anyway(), quiet_maximum_warnings():
            sp = pl.midpoint_spells(pd)
            m = PP._fit_transitions(sp, np.zeros((sp.x.size, 0)), f, clock)
            starts["middle"] = [m[q] for q in pd.tm.transitions]
    except Exception as err:
        starts["middle"] = kept["models"]
        print("no middle", type(err).__name__, str(err)[:80])
    own = np.random.default_rng([seed, k])
    for r in range(2):
        starts[f"r{r}"] = [
            f[0].from_params(
                [own.uniform(2, 9), own.uniform(0.5, 4)]
                if dist is Weibull
                else [own.uniform(0.5, 2.2), own.uniform(0.3, 1.5)]
            )
            for _ in tr
        ]
    rec = {}
    for name, st in starts.items():
        lik = PP._likelihood(pd, f, clock)
        lik.plan(st) if clock == "forward" else None
        at = lik.neg_ll(st)
        c = time.time()
        try:
            j = real(PP, pd, f, clock, st)
            rec[name] = (at, j.neg_ll, time.time() - c, j.maximum)
        except Exception as err:
            rec[name] = (at, 1e9, time.time() - c, "error")
    b = min(v[1] for v in rec.values())
    rows.append((shape, rec, b))
    if b < rec["today"][1] - 0.01 or b < rec["middle"][1] - 0.01:
        print(
            k,
            shape,
            dist.name,
            units,
            {
                n: (
                    round(v[0] - b, 2),
                    round(v[1] - b, 4),
                    round(v[2], 1),
                    v[3],
                )
                for n, v in rec.items()
            },
            flush=True,
        )
short = lambda f: sum(f(r) > b + 0.01 for _, r, b in rows)
print(
    "SUM",
    clock,
    len(rows),
    "today",
    short(lambda r: r["today"][1]),
    "middle",
    short(lambda r: r["middle"][1]),
    "both",
    short(lambda r: min(r["today"][1], r["middle"][1])),
    "the better at the start",
    short(lambda r: min((r["today"], r["middle"]))[1]),
    "time today",
    np.mean([r["today"][2] for _, r, _ in rows]).round(2),
    "middle",
    np.mean([r["middle"][2] for _, r, _ in rows]).round(2),
)
