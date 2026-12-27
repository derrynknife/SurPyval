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
    if isinstance(r[0],str) or isinstance(r[1],str): print("refused same" if r[0]==r[1] else "refused DIFFERENT",t,"" if r[0]==r[1] else [q if isinstance(q,str) else "FITS" for q in r],flush=True); return
    ok=r[0][0].shape==r[1][0].shape and np.allclose(r[0][0],r[1][0],rtol=tol,atol=tol,equal_nan=True); print("same" if ok else "DIFFERS",t,"" if ok else (r[0][0][:6],r[1][0][:6]),"" if r[0][1]==r[1][1] else ("WARNINGS",r[0][1],r[1][1]),flush=True)
W=sp.Weibull
go("fit_bayes offset",lambda d:(lambda m:[m.sf([5.,9.])])(W.fit_bayes(**d,offset=True)))
go("fit_bayes, all running with tr",lambda d:W.fit_bayes(**d).sf([5.,9.]),all1)
go("fit_bayes AH",lambda d:sp.WeibullAH.fit_bayes(d["x"],Zg,c=d["c"],tr=d["tr"]).sf([5.,9.],np.array([[1.]])))
go("fit_bayes PH all running",lambda d:sp.WeibullPH.fit_bayes(d["x"],Zg,c=d["c"],tr=d["tr"]).sf([5.,9.],np.array([[1.]])),all1)
go("Royston-Parmar bayes",lambda d:sp.RoystonParmar.fit_bayes(**d,df=2).sf([5.,9.]))
go("diagnose Weibull",lambda d:W.fit(**d).diagnose(n_boot=2,random_state=1).table)
go("LR bound of lfp",lambda d:W.fit(**d,lfp=True).cb([5.,9.],method="lr"))
go("LR bound with offset",lambda d:W.fit(**d,offset=True).cb([6.,9.],method="lr"),tol=1e-3)
go("function check offset",lambda d:vars(W.fit(**d,offset=True).bound_check("gamma")),tol=1e-3)
go("MPP offset",lambda d:W.fit(**d,how="MPP",heuristic="Turnbull",offset=True).params)
go("mixture",lambda d:sp.MixtureModel.fit(**d,dist=W,m=2).neg_ll())
for s in("log-rank","deviance","conditional"):
    for kw in(dict(split_rule=s),dict(selection="ctree") if s=="conditional" else dict(split=s)):
        go(f"tree {kw}",lambda d:ml.SurvivalTree.fit(d["x"],Zg,c=d["c"],tr=d["tr"],random_state=1,min_leaf_failures=12,**kw).sf([5.,9.],np.array([[0.],[1.]]),grid=True))
go("tree conditional inference",lambda d:ml.SurvivalTree.fit(d["x"],Zg,c=d["c"],tr=d["tr"],random_state=1,min_leaf_failures=12,selection="conditional").sf([5.,9.],np.array([[0.],[1.]]),grid=True))
for nm in("WeibullPH","LogNormalAFT","WeibullPO","CoxPH"): go(nm+" all running",lambda d:(lambda m:[m.neg_ll(),m.bic()])(getattr(sp,nm).fit(d["x"],Zg,c=d["c"],tr=d["tr"])),all1)
L=sp.AcceleratedLife(W,sp.InversePower) if hasattr(sp,"InversePower") else None
if L: go("AcceleratedLife diagnose",lambda d:L.fit(d["x"],Zg+1,c=d["c"],tr=d["tr"]).diagnose(n_boot=2,random_state=1).table)
