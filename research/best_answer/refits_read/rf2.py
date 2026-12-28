# how far a looked-at value (tol 1e-3) is from the solved one
import warnings; warnings.simplefilter("ignore")
import numpy as np; from surpyval.univariate.regression.frailty import _mixed_cox as M; from surpyval import CoxFrailty
E={"i":[],"p":[]}; o=M.MixedCoxEngine.solve
def solve(self,psi,beta0=None,tol=M._NEWTON_TOL):
    r=o(self,psi,beta0,tol)
    if tol>M._NEWTON_TOL and not getattr(self,"_in",False):
        self._in=True; last=self.last; q=o(self,psi,beta0); self.evaluations.pop(tuple(np.round(np.asarray(psi,float),15)),None); self.last=last; self._in=False; E["i"].append((abs(r.ilik-q.ilik),float(psi[0]))); E["p"].append(abs(r.ppl-q.ppl))
    return r
M.MixedCoxEngine.solve=solve
for s in range(60):
    r=np.random.default_rng([103,s]); G=int(r.choice([4,8,20])); m=int(r.choice([3,8])); n=G*m; g=np.repeat(np.arange(G),m); Z=r.normal(size=(n,1)); x=r.weibull(1.3,n)*np.exp(-.5*Z[:,0]-r.choice([0,.5,2])*r.normal(size=G)[g]); c=(r.random(n)<.3).astype(int)
    with M.a_refit():
        try: CoxFrailty.fit(x,Z,c=c,groups=g,family="lognormal")
        except Exception as e: pass
e=np.array(E["i"]); print(len(e),"ilik off: median %.1e 95%% %.1e max %.1e at sd %g"%(np.median(e[:,0]),np.quantile(e[:,0],.95),e[:,0].max(),e[e[:,0].argmax(),1]),"| ppl off max %.1e"%max(E["p"]))
