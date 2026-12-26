"""Is there a member better than what the fit gives, or than what "no finite maximum" allows?"""
import json,sys,numpy as np,surpyval as sp
from scipy.optimize import minimize
from collections import Counter
from surpyval.univariate.parametric import _negative_binomial_windows as nb,_beta_geometric_windows as bg
np.seterr(all="ignore"); src=open("unusual.py").read().split("rows=list")[0]; sys.argv=["x","y","0","1"]; exec(src); D=dict(sets()); C=Counter()
for r in map(json.loads,open("new.json")):
    if r["f"] not in("NB","BG"): continue
    C[(r["f"],"check",r.get("check"))]+=1
    
    try: d=sp.SurpyvalData(**D[r["name"]])
    except ValueError: continue
    mod=nb if r["f"]=="NB" else bg
    try: R=mod.windowed(d)
    except Exception as e: print("ERR",r["name"],e); continue
    if R is None: C[(r["f"],"not looked at")]+=1; continue
    if r["f"]=="NB":
        val=lambda z: R.at(z[:,0],-np.exp(z[:,1]))[0]; g=np.array([(u,v) for u in np.linspace(-20,14,69) for v in np.linspace(-16,3.5,79)])
    else:
        val=lambda z: R.value(np.exp(z[:,:1]),np.exp(z[:,1:]))[0]; g=np.array([(u,v) for u in np.linspace(-22,22,89) for v in np.linspace(-22,22,89)])
    V=np.concatenate([val(g[i:i+400]) for i in range(0,len(g),400)]); V=np.where(np.isnan(V),-np.inf,V); best=-np.inf
    for i in np.argsort(V)[::-1][[0,1,5,20,100,400]]:
        m=minimize(lambda z:-np.nan_to_num(val(z[None])[0],nan=-1e300,neginf=-1e300),g[i],method="Nelder-Mead",options=dict(xatol=1e-9,fatol=1e-12,maxiter=1500))
        if -m.fun>best: best,at=-m.fun,m.x
    e=max(x.log_likelihood for x in mod.edges(R)); tol=1e-7*max(1,abs(best))
    if "err" in r:
        C[(r["f"],"refused, "+("a member above the edges" if best>e+tol else "none above"))]+=1
        if best>e+tol: print("REFUSED THOUGH",r["name"],r["f"],best,e,at,r["msg"][:160])
        continue
    if best>r["ll"]+tol and not (r["max"]=="no finite maximum"): print("BETTER",r["name"],r["f"],"fit",r["ll"],r["max"],"search",best,at,"edge",e); C["better"]+=1
    if r["max"]=="no finite maximum":
        C[(r["f"],"none said")]+=1
        if best>e+tol: print("NONE SAID THOUGH",r["name"],r["f"],best,e,at,r["ll"])
    if r["max"]=="verified" or r.get("check")=="proven":
        C[(r["f"],"proven")]+=1
        if best>r["ll"]+1.1e-6*max(1,1): print("WRONG PROOF",r["name"],r["f"],r["ll"],best,r["gap"])
for k,v in C.items(): print(k,v)
