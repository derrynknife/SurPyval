"""Bounds of a Weibull, LogNormal or LogLogistic with an offset: run.py OUT FROM TO; which ones are the direct ones is noted"""
import sys,json,time,warnings,numpy as np,surpyval as sp
def case(j):
    r=np.random.default_rng([281228,106,j]); nm=("Weibull","LogNormal","LogLogistic")[j%3]; m=int(r.choice([8,15,30,80,300],p=[.2,.3,.3,.15,.05])); D=getattr(sp,nm); g=float(r.choice([5,0,-20,200])); sh=float(r.choice([1.3,2,4])); unit=float(r.choice([1,1,1e-5,1e6]))
    x={"Weibull":10*r.weibull(sh,m),"LogNormal":10*np.exp(r.normal(0,1/sh,m)),"LogLogistic":10*(1/r.uniform(size=m)-1)**(-1/sh)}[nm]+g
    lo,hi=x.copy(),x.copy(); u=r.uniform(size=m); kind=j%5; first=np.argmin(x)
    if kind in(0,1,3): q=(u<.35); q[first]=False; e=float(r.choice([.02,.1,.5]))*(x-g+.5); lo[q]=np.maximum(x-e*r.uniform(size=m),x.min()+(1e-9 if j%2 else 0))[q]; hi[q]=(x+e*r.uniform(.1,1,m))[q]
    if kind in(1,2,3): q=(u>.75); q[first]=False; lo[q]=(x-(x-g)*r.uniform(0,.8,m))[q]; hi[q]=np.inf
    if kind==3 and m>10: q=(u>.35)&(u<.42); lo[q]=-np.inf
    if kind==4: q=u<.3; q[first]=False; lo[q]=np.floor(x)[q]; hi[q]=lo[q]+1; lo[q]=np.maximum(lo[q],x.min()); hi[q]=np.maximum(hi[q],lo[q]+.5)
    n=r.integers(1,5,m) if j%7==0 else None
    return nm,D,dict(xl=lo*unit,xr=hi*unit,**({} if n is None else dict(n=n))),r,unit
if __name__=="__main__":
    out=open(sys.argv[1],"w")
    for j in range(int(sys.argv[2]),int(sys.argv[3])):
        nm,D,kw,r,unit=case(j); R=dict(j=j,nm=nm,kind=j%5,m=len(kw['xl']))
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter("always")
            try: M=D.fit(offset=True,**kw)
            except Exception as e: R["fit"]=repr(e)[:90]; print(json.dumps(R),file=out,flush=True); continue
            al=[.05,.2,.01][j%3 if j%2 else (j//3)%3]; f=np.sort(kw['xl'][kw['xl']==kw['xr']]); t0=float(f[0]-(f[-1]-f[0])*r.uniform(.001,.2)); ts=[t0,float(np.quantile(f,.3)),float(f[-1]*1.1-f[0]*.1)]
            R.update(p=[float(M.gamma)]+np.asarray(M.params,float).tolist(),al=al,mx=M.maximum,ts=ts); v={};T={}
            Q=[("param",k) for k in M.param_map]+[("sf",t) for t in ts]+[("quantile",p) for p in(.01,.5)]
            for k,a in Q:
                t=time.process_time()
                try: o=M.param_cb(a,alpha_ci=al,method="lr") if k=="param" else M.cb([a],on="sf",alpha_ci=al,method="lr") if k=="sf" else M.quantile_cb(a,alpha_ci=al,method="lr"); o=np.asarray(o,float).ravel().tolist()
                except Exception as e: o=repr(e)[:120]
                v[f"{k}:{a}"]=o; T[f"{k}:{a}"]=round(time.process_time()-t,2)
            R["v"]=v;R["t"]=T
        R["w"]=[str(q.message)[:220] for q in W]; print(json.dumps(R),file=out,flush=True)
