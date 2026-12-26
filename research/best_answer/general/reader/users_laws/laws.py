"""Laws of the user's own that carry the class name of one of SurPyval's: an
even mixture of that law and a fixed one."""
import autograd.numpy as anp
import numpy as np
import surpyval as sp

def _sf0(kind, x):
    x = anp.array(x)
    if kind == "positive": return anp.exp(-x / 9.0)
    if kind == "line": return 1 / (1 + anp.exp((x - 9.0) / 3.0))
    return 1.0 - x
def _df0(kind, x):
    x = anp.array(x)
    if kind == "positive": return anp.exp(-x / 9.0) / 9.0
    if kind == "line": return _sf0(kind, x) * (1 - _sf0(kind, x)) / 3.0
    return 1.0 + 0.0 * x
def mine(name):
    law = getattr(sp, name); base = type(law)
    kind = {"Normal": "line", "Gumbel": "line", "Logistic": "line", "GumbelLEV": "line", "Beta": "unit", "Beta4":"line"}.get(name, "positive")
    def sf(self, x, *p): return 0.5 * (law.sf(x, *p) + _sf0(kind, x))
    def df(self, x, *p): return 0.5 * (law.df(x, *p) + _df0(kind, x))
    d = dict(sf=sf, df=df, ff=lambda s, x, *p: 1.0 - s.sf(x, *p), hf=lambda s, x, *p: s.df(x, *p) / s.sf(x, *p),
        Hf=lambda s, x, *p: -anp.log(s.sf(x, *p)), log_sf=lambda s, x, *p: anp.log(s.sf(x, *p)),
        log_ff=lambda s, x, *p: anp.log(s.ff(x, *p)), log_df=lambda s, x, *p: anp.log(s.df(x, *p)), log_hf=lambda s, x, *p: anp.log(s.hf(x, *p)))
    cls = type(base.__name__, (base,), d); cls.__module__ = "users_law"
    try: return cls(name)
    except TypeError:
        out = cls.__new__(cls); out.__dict__.update(law.__dict__); return out
def my_process(name):
    law = getattr(sp, name); base = type(law)
    d = dict(cif=lambda s, x, *p: 0.5 * (law.cif(x, *p) + 3 * anp.array(x) ** 0.5), iif=lambda s, x, *p: 0.5 * (law.iif(x, *p) + 1.5 * anp.array(x) ** -0.5),
        log_iif=lambda s, x, *p: anp.log(s.iif(x, *p)))
    cls = type(base.__name__, (base,), d); cls.__module__ = "users_law"
    return cls()
