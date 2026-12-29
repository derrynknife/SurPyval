"""A law of the user's own that is one of ours with its parameters measured otherwise."""

import copy, numpy as np, surpyval as sp

FN = ("hf", "Hf", "sf", "ff", "df", "log_sf", "log_ff", "log_df")


def maps(F):
    out = []
    ends = np.isnan(np.asarray(F.support, float)).any()
    for i, (lo, hi) in enumerate(F.bounds):
        if ends and lo is None:
            out.append((lambda v: v, lambda v: v))
            continue
        if lo == 0 and hi is None:
            out.append((lambda v: 2 * v, lambda v: v / 2))
        elif lo == 0 and hi == 1:
            out.append((lambda v: 1 - v, lambda v: 1 - v))
        elif lo is None and hi is None:
            out.append((lambda v: v + 1, lambda v: v - 1))
        else:
            out.append((lambda v: v, lambda v: v))
    return out


def to(F, p):
    return [m[0](v) for m, v in zip(maps(F), p)]


def back(F, p):
    return [m[1](v) for m, v in zip(maps(F), p)]


def fn(F, n, m):
    g = getattr(F, n)
    return lambda x, *p: g(x, *[a[0](v) for a, v in zip(m, p)])


def mine(name, mode="class"):
    F = getattr(sp, name) if isinstance(name, str) else name
    m = maps(F)
    if mode == "object":
        L = copy.copy(F)
        for n in FN:
            setattr(L, n, fn(F, n, m))
        return L
    d = {n: (lambda f: lambda self, x, *p: f(x, *p))(fn(F, n, m)) for n in FN}
    d["__module__"] = "mine"
    if mode == "two":
        d = {k: v for k, v in d.items() if k in ("Hf", "hf", "__module__")}
    return type("Mine", (type(F),), d)("Mine" + F.name)
