"""Fits on truncated data on one tree: likelihood, other peaks, exact count,
table, print, and the same once saved. Seeds 0..119 fixed first."""
import json,sys,warnings,time,numpy as np,surpyval as sp; warnings.simplefilter("ignore"); k=int(sys.argv[1])
L=["Weibull","Gumbel","GumbelLEV","LogNormal","Normal","Gompertz","Exponential","Rayleigh","Gamma","InverseGaussian"]
for s in range(120):
    if s%4!=k: continue
    r=np.random.default_rng([4040,s]); n=int(r.integers(4,30)); x=np.round(20*r.weibull(r.uniform(.5,3),n),1)+.1; c=r.choice([0,0,1,-1],n); X=np.column_stack([x,x]); iv=r.random(n)<.25; X[iv,1]=x[iv]*r.uniform(1.2,4,iv.sum()); c[iv]=2
    tl=np.where(r.random(n)<.5,np.round(X[:,0]*r.uniform(0,.9,n),2),0.); tr=np.where(r.random(n)<.4,np.round(X[:,1]*r.uniform(1.1,4,n),1),np.inf); tl[c==-1]=0
    if s%3==0: c[:]=np.where(c==1,1,0); X[:,1]=X[:,0]
    if s%4==1: tr[:]=np.inf
    for nm in (L[s%10],L[s%3]):
        o=[f"{s} {nm}"]; t=time.time()
        try:
            m=getattr(sp,nm).fit(X,c=c,tl=tl,tr=tr); o+=[m.maximum,round(float(m.neg_ll()),7),[round(p.below,5) for p in m.other_peaks] if hasattr(type(m),"other_peaks") else None]
            if hasattr(m,"solution"):
                q=m.solution.count_optima(); b=sp.from_dict(json.loads(json.dumps(m.to_dict()))).solution.count_optima()
                o+=[[q.number,q.how,q.theorem],(b.number,b.how,b.theorem)==(q.number,q.how,q.theorem) or [b.number,b.how,b.why],[round(z.below_best,5) for z in m.solution.optima or []]]
                str(m.solution); m.solution.exists
                if m.solution.optima: m.solution.compare(at=[5,20])
        except Exception as e: o+=["!"+type(e).__name__,str(e)[:120]]
        print(json.dumps([*o,round(time.time()-t,2)]),flush=True)
