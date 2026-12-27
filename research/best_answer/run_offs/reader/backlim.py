"""Moved answers beside every limit that the code itself can work out, from the old and the new place, looked at both ways."""
import sys,warnings; sys.argv=["x"]; exec(open("../wt/backpeak.py").read().split('if __name__=="__main__"')[0]); import surpyval as sp
from surpyval.univariate.regression import _rare_groups as G
from surpyval.univariate.parametric.fitters._truncated_maximum import best_limit
K={"W":"Proportional Hazard","P":"x"}; warnings.simplefilter("ignore")
from surpyval.univariate.regression.kinds import *
KD={"WPH":(PROPORTIONAL_HAZARD,sp.Weibull),"POLL":(PROPORTIONAL_ODDS,sp.LogLogistic),"WAFT":(ACCELERATED_FAILURE_TIME,sp.Weibull),"LLAFT":(ACCELERATED_FAILURE_TIME,sp.LogLogistic),"ExpPH":(PROPORTIONAL_HAZARD,sp.Exponential),"GumPH":(PROPORTIONAL_HAZARD,sp.Gumbel),"LogisPO":(PROPORTIONAL_ODDS,sp.Logistic),"GomPH":(PROPORTIONAL_HAZARD,sp.Gompertz)}
n_=0
for key in sorted(a.keys()&b.keys()):
    p,q=a[key],b[key]
    if p[2:-1]==q[2:-1] or len(q)!=8 or len(p)!=8 or key[1] not in KD: continue
    k,_=data(key[0]); n_+=1; D=sp.SurpyvalData(x=k["x"],c=k["c"],n=k["n"],tl=k.get("tl"),tr=k.get("tr")); D.add_covariates(k["Z"]); kind,dist=KD[key[1]]; o=[]
    for w,at in (("old",p[4]),("new",q[4])):
        for t in (False,True):
            try: g=G.rare_groups(kind,dist,D,at,thorough=t); o.append(None if g is None else round(g.limit.log_likelihood-q[3],7))
            except Exception as e: o.append(repr(e)[:40])
    l=best_limit(dist,D); al=G.all_rare(kind,dist,D,q[4]); o+=[None if v is None else round(v-q[3],7) for v in (l and l.log_likelihood,al and al.limit.log_likelihood)]
    flag=[v for v in o if isinstance(v,float) and v>0]; print(key,q[2],"limits less the answer: old, old thorough, new, new thorough, own law, all rare",o,"<== ABOVE" if flag else "")
print(n_)
