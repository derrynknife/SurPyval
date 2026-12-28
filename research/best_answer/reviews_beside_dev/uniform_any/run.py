"""Uniform.fit on small data of every kind beside ua/lib.py: run.py OUT FROM TO"""
import sys,json,time,warnings,numpy as np; sys.path.insert(0,'ua'); import surpyval as sp; from lib import *
def case(j):
    r=np.random.default_rng([281228,99,j]); m=int(r.choice([1,2,3,4,6,9,15],p=[.05,.12,.18,.2,.2,.15,.1])); tie=r.uniform()<.5
    lo0=float(r.choice([0,0,3,-5])); x=lo0+r.uniform(0,10,m); x=np.round(x) if tie else x
    kind=str(r.choice(["r","l","rl","i","all","groups","run"])); c=np.zeros(m,int); u=r.uniform(size=m)
    if kind in("r","rl","all"): c[u<.4]=1
    if kind=="run": c[u<.8]=1
    if kind in("l",): c[u<.4]=-1
    if kind in("rl","all"): c[u>.75]=-1
    lo=np.where(c==-1,-INF,x); hi=np.where(c==1,INF,x)
    if kind in("i","all"): q=r.uniform(size=m)<.45; lo[q]=x[q]; hi[q]=x[q]+(r.integers(1,4,m) if tie else r.uniform(.1,4,m))[q]
    if kind=="groups": e=np.sort(np.round(lo0+r.uniform(0,10,3),0 if tie else 3)); e=np.unique(e); k=np.searchsorted(e,x); E=np.r_[-INF if r.uniform()<.5 else lo0-1,e,INF]; lo,hi=E[k],E[k+1]
    win=str(r.choice(["no","tl","tr","both","tl0"],p=[.3,.25,.15,.15,.15])); a=np.where(np.isfinite(lo),lo,hi); b=np.where(np.isfinite(hi),hi,lo); t=np.full(m,-INF); R=np.full(m,INF); g=lambda: (r.integers(1,5,m).astype(float) if tie else r.uniform(.05,5,m))
    if win in("tl","both"): q=r.uniform(size=m)<.6; t[q]=(a-g()*(r.uniform(size=m)<.9))[q]
    if win=="tl0": t[:]=min(0.,a.min()-1)
    if win in("tr","both"): q=r.uniform(size=m)<.5; R[q]=(b+g()*(r.uniform(size=m)<.9))[q]
    n=r.integers(1,8,m)*int(r.choice([1,1,1000])) if r.uniform()<.4 else None; unit=float(r.choice([1,1,1,1e-6,1e6]))
    kw=dict(xl=lo*unit,xr=hi*unit)
    if win!="no": kw["tl"]=t*unit; kw["tr"]=R*unit
    if n is not None: kw["n"]=n
    return kw,dict(j=j,m=m,kind=kind,win=win,tie=bool(tie),unit=unit)
if __name__=="__main__":
    out=open(sys.argv[1],"w")
    for j in range(int(sys.argv[2]),int(sys.argv[3])):
        kw,d=case(j); t0=time.process_time()
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter("always")
            try: M=sp.Uniform.fit(**kw); d.update(p=np.asarray(M.params,float).tolist(),mx=M.maximum,gap=M.maximum_gap,opt=M.optimizer,o=[(q.params.tolist(),q.below_best) for q in M.solution.optima],nll=float(M.neg_ll()),ex=bool(M.maximum_exists) if M.maximum_exists is not None else None)
            except Exception as e: d["err"]=type(e).__name__+": "+str(e)[:420]
        d["t"]=round(time.process_time()-t0,2); d["w"]=[str(q.message)[:160] for q in W]
        try:
            R=rows(**{k:v for k,v in kw.items()}); u=d["unit"]; R=tuple(v/u if k<4 else v for k,v in enumerate(R)); s=float(np.sum(R[4][R[5]]))*np.log(u)
            B,e=best(R,[np.array(d["p"])/u] if "p" in d else ()); d.update(best=[(float(v),float(a),float(b)) for v,a,b in B[:5]],edge=[float(q) for q in e],mine=float(L(R,*(np.array(d["p"])/u))) if "p" in d else None,s=s)
        except Exception as e: d["ref"]=repr(e)[:200]
        print(json.dumps(d),file=out,flush=True)
