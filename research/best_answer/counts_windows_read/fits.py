"""Whole fits; same data on two trees. json: status, value, params."""
import sys,json,warnings,numpy as np
import surpyval as sp
part=int(sys.argv[1]); rng=np.random.default_rng([774,part]); out=[]; inf=np.inf
import time; t0=time.time()
for it in range(int(sys.argv[2])):
    k=int(rng.integers(2,12)); L=int(rng.choice([2,5,20,80])); mode=int(rng.integers(5))
    low=np.where(rng.random(k)<[.0,1.,.5,.5,.3][mode],rng.integers(1,L+1,k),0).astype(float)
    high=np.where(rng.random(k)<[1.,.0,.5,.2,0.8][mode],low+rng.integers(0,2*L+1,k),inf)
    r=np.exp(rng.uniform(-2.5,3)); m=np.exp(rng.uniform(-.5,np.log(L)+.5))
    y=np.minimum(low+rng.negative_binomial(r,r/(r+m),k),high); kind=rng.random(k)
    late=kind<.2; run=(kind>.2)&(kind<.45)&(y<high)
    c=np.where(late,-1,np.where(run,1,0)); x=np.where(run,y,y)+1
    x=np.where(run,y+1,x)
    n=np.where(rng.random(k)<.1,50,rng.integers(1,4,k))
    t=np.column_stack([low,high+1])
    if not (np.any(low>0) or np.any(np.isfinite(high))): continue
    rec=dict(x=x.tolist(),c=c.tolist(),n=n.tolist(),t=t.tolist())
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            M=sp.NegativeBinomial.fit(x,c,n,t=t); rec.update(ll=-float(M.neg_ll()),p=np.asarray(M.params).tolist(),max=M.maximum)
            if hasattr(M,"maximum_check"):
                ck=M.maximum_check(); rec.update(ck=ck.status,gap=getattr(ck,"gap",None),ex=ck.maximum_exists)
        except Exception as e: rec.update(err=type(e).__name__+": "+str(e)[:160])
        rec["w"]=[str(z.message)[:110] for z in w]
    out.append(rec)
json.dump(out,open(sys.argv[3],"w")); print(len(out),time.time()-t0)
