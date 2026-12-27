"""When does the note go over to the second search, and is it the same way?  FIRST LAST"""
import sys,warnings,numpy as np,surpyval as sp; from collections import Counter
from surpyval.univariate.parametric.optimised_fit import OptimisedFitMixin as O
warnings.simplefilter("ignore"); np.seterr(all="ignore"); C=Counter(); seen=[]; old=O._still_runs_off
def spy(self,results,found):
    before=list(found.get("_runaway") or []); old(self,results,found); now=list(found.get("_runaway") or [])
    n=list(results.get("_runaway") or [])
    if n and not found.get("_verified"):
        seen.append((self.name,n,[float(results["params"][self.parameter_names.index(k)]) for k in n if k in self.parameter_names],[float(found["params"][self.parameter_names.index(k)]) for k in n if k in self.parameter_names],results.get("_runaway_limits"),now!=before,float(results["_neg_ll"]-found["_neg_ll"])))
O._still_runs_off=spy
for s in range(int(sys.argv[1]),int(sys.argv[2])):
    r=np.random.default_rng([s,2404]); n=int(r.choice([4,8,12,24])); x=np.round((r.weibull(r.choice([.7,2,4]),n)+r.choice([0,1]))*10.**r.integers(-2,3),4)+1e-4; c=np.array([r.choice([-1,0,1,2],p=[(.7,.0,.3,0),(.25,.25,.25,.25),(.6,.2,.2,0),(.1,.6,.3,0)][s%4]) for _ in x])
    X=np.c_[x,np.where(c==2,x*1.6,x)]; 
    for D in (sp.ExpoWeibull,sp.GeneralizedGamma,sp.GeneralizedF)[:3 if s%4==0 else 1]:
        seen.clear()
        try: m=D.fit(X,c=c); C[D.name,m.maximum]+=1; lab=m.maximum
        except Exception as e: C[D.name,type(e).__name__]+=1; lab=type(e).__name__
        for q in seen: print(s,lab,*q,flush=True)
print(C)
