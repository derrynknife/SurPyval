"""Fits told that all rates rise together: is there anything higher at finite rates?"""
import sys,json,warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
from scipy.optimize import minimize
src=open("ratesx.py").read(); n=0
for f,s,g in (("r_pn.json",20461241,"SHAPES[i%5]"),("r2_pn.json",20461244,"SHAPES[[1,0,1][i%3]]")):
    R=[r for r in json.load(open(f)) if any("rise together" in w for w in r[5]) and r[3]>1e-5]
    for r0 in R:
        body=src[src.index("SHAPES="):src.index("    t0=time.time()")].replace("SHAPES[i%5]",g).replace('([int(v) for v in sys.argv[5].split(",")] if len(sys.argv)>5 else range(a,b))',f"[{r0[0]}]"); ns=dict(np=np,sys=sys,seed=s); exec(body,ns)
        m=sp.PanelMultiState.fit(ns["X"],ns["S"],ns["I"],transitions=ns["tr"]); lik=m._likelihood(); rg=np.random.default_rng(1); best=lik.fun(m._theta)
        with np.errstate(all="ignore"):
            for k in range(25):
                o=minimize(lik.fun,rg.normal(0,2,m._theta.size),jac=lik.jac,method="BFGS"); 
                if o.fun<best-1e-6: best=float(o.fun); at=o.x
        n+=1
        if best<lik.fun(m._theta)-1e-6: print("HIGHER ELSEWHERE",f,r0[0],"fit",round(r0[3],6),"mine",round(best,6),np.round(np.exp(at),4))
print("told and searched",n)
