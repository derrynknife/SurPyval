"""A trial mend, put on from outside: a search only STARTS from a shape of at
most a million a step, the mean rate kept (as GammaProcess._start has it)."""
import numpy as np
from surpyval.degradation import GammaProcess, bayes
def cap(a,b,dt):
    f=max(1.0,a/(1e6/float(np.mean(dt)))) if np.isfinite(a) else np.inf
    return (a/f,b/f)
old=GammaProcess._censored_fit.__func__
def fit(cls,dt,dy,zero,resolution,s,verify=True):
    a,b,g,m=old(cls,dt,dy,zero,resolution,s,verify)
    if not verify:
        if not (np.isfinite(a) and np.isfinite(b)): a,b=cls._start(dt[~zero],dy[~zero])
        a,b=cap(a,b,dt)
    return a,b,g,m
GammaProcess._censored_fit=classmethod(fit)
def start(self):
    t=np.array(self.estimates(),dtype=float)
    if self.kind=="gamma": t[0],t[1]=cap(t[0],t[1],self.dt)
    return t
bayes.ProcessTarget.start=start
