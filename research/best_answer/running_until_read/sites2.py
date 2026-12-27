import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp, signal
from surpyval import ml
inf=np.inf
def both(x,c,tr): m=(c==1)&np.isfinite(tr); return dict(x=x,c=c,tr=tr),dict(x=np.column_stack([x,np.where(m,tr,x)]),c=np.where(m,2,c),tr=tr)
g=np.random.default_rng(4); n=40; Zg=np.repeat([0.,1.],20)[:,None]; life=np.where(Zg[:,0]==0,8,13)*g.weibull(2.2,n)+2
c=np.where(np.arange(n)%3==0,1,0); c[1::9]=1; x=np.round(np.where(c==1,.7*life,life),2); tr=np.where((c==1)&(np.arange(n)%3==0),np.round(life+2,2),inf); A,B=both(x,c,tr)
all1=both(np.round(.6*life,2),np.ones(n,int),np.round(life+3,2))
def flat(v):
    import pandas as pd
    if isinstance(v,dict): return [q for k in v for q in flat(v[k])]
    if isinstance(v,pd.DataFrame): return flat(v.select_dtypes("number").to_numpy())
    if isinstance(v,(list,tuple)): return [q for k in v for q in flat(k)]
    try: return np.ravel(np.asarray(v,float)).tolist()
    except Exception: return []
class TO(BaseException): pass
def boom(*a): raise TO()
signal.signal(signal.SIGALRM,boom)
def go(t,f,P=(A,B),tol=1e-4):
    r=[]
    for d in P:
        signal.alarm(100)
        try:
            with warnings.catch_warnings(record=True) as W: warnings.simplefilter("always"); v=f(d); r.append((np.array(flat(v)),sorted({str(w.message)[:60] for w in W})))
        except TO: r.append("time")
        except Exception as e: r.append(type(e).__name__+": "+str(e)[:200])
        signal.alarm(0)
    if isinstance(r[0],str) or isinstance(r[1],str): print("refused same" if r[0]==r[1] else "refused DIFFERENT",t,r[0][:170] if r[0]==r[1] else [q if isinstance(q,str) else "FITS" for q in r],flush=True); return
    ok=r[0][0].shape==r[1][0].shape and np.allclose(r[0][0],r[1][0],rtol=tol,atol=tol,equal_nan=True); print("same" if ok else "DIFFERS",t,"" if ok else (r[0][0][:6],r[1][0][:6]),"" if r[0][1]==r[1][1] else ("WARNINGS",r[0][1],r[1][1]),flush=True)
W=sp.Weibull

P=sp.prior
go("fit_bayes offset laplace",lambda d:W.fit_bayes(**d,offset=True,engine="laplace").sf([5.,9.]))
pr={"alpha":P.between(4.,30.),"beta":P.between(1.,4.)}
go("fit_bayes, all running with tr, priors",lambda d:W.fit_bayes(**d,priors=pr).sf([5.,9.]),all1)
go("fit_bayes, all running, no priors",lambda d:W.fit_bayes(**d).sf([5.,9.]),all1)
go("fit_bayes AH",lambda d:sp.WeibullAH.fit_bayes(d["x"],Z=Zg,c=d["c"],tr=d["tr"]).params)
go("power prior words",lambda d:str(P.power(sp.SurpyvalData(**d),.5) if hasattr(P,"power") else 0) and [0.])
for k in("weibull","exponential","non-parametric"):
  for sel in("greedy","ctree"):
    for mf in(2,12,16): go(f"tree {k} {sel} {mf}",lambda d:ml.SurvivalTree.fit(d["x"],Zg,c=d["c"],tr=d["tr"],random_state=1,min_leaf_failures=mf,kind=k,selection=sel).sf([5.,9.],np.array([[0.],[1.]]),grid=True))
for nm in("InversePower","Power","Arrhenius"):
    if hasattr(sp,nm):
        Z3=np.tile([1.,2.,3.,4.],10)[:,None]
        go("AcceleratedLife "+nm,lambda d:(lambda m:[m.neg_ll(),m.bic(),flat(m.diagnose().table)])(sp.AcceleratedLife(W,getattr(sp,nm)).fit(d["x"],Z3,c=d["c"],tr=d["tr"])),tol=1e-3); break
go("Data line",lambda d:[print("   ",[l for l in str(W.fit(**d)).splitlines() if l.startswith("Data")])])
