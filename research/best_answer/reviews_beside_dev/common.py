import json,time,warnings,sys,numpy as np
def run(cases,out,part,parts):
    f=open(out,"w")
    for k,(name,call) in enumerate(cases):
        if k%parts!=part: continue
        rec=dict(k=k,name=name); t=time.perf_counter()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                m=call(); rec["sec"]=time.perf_counter()-t
                nll=getattr(m,"_neg_ll",None); 
                if nll is None or callable(nll):
                    nll=-m.log_likelihood if not callable(getattr(m,"log_likelihood",None)) else -m.log_likelihood()
                rec.update(ll=-float(nll),max=getattr(m,"maximum",None),gap=getattr(m,"maximum_gap",None))
                th=getattr(m,"theta",None); rec["theta"]=None if th is None else np.atleast_1d(np.asarray(th,float)).tolist()
                p=getattr(m,"beta",None); p=getattr(m,"params",None) if p is None or callable(p) else p
                if isinstance(p,dict): p=np.concatenate([np.ravel(v) for v in p.values()])
                try: rec["p"]=np.ravel(np.asarray(p,float)).tolist()
                except Exception: rec["p"]=None
            except Exception as e:
                rec.update(err=type(e).__name__+": "+str(e)[:300],sec=time.perf_counter()-t)
            rec["w"]=[str(z.message)[:220] for z in w]
        f.write(json.dumps(rec)+"\n"); f.flush()
def frail_sample(seed):
    r=np.random.default_rng([4401,seed]); G=int(r.choice([1,2,3,6,12,30],p=[.08,.12,.15,.25,.25,.15])); size=r.integers(1,int(r.choice([3,6,12]))+1,G)
    g=np.repeat(np.arange(G),size); N=g.size; th=r.choice([0,.3,1,5]); u=r.gamma(1/th,th,G) if th else np.ones(G); u=np.maximum(u,1e-3)
    p=int(r.integers(0,3)); Z=np.column_stack([r.normal(size=N),r.integers(0,2,N)])[:,:p] if p else None
    eta=(Z@np.array([.7,-.5])[:p]) if p else 0; x=10*(r.exponential(size=N)/(u[g]*np.exp(eta)))**(1/r.choice([.8,1.5,3])); 
    end=np.quantile(x,r.choice([.5,.8,1.])) * r.uniform(.6,1.6,N) if r.random()<.75 else np.full(N,np.inf)
    c=(x>end).astype(int); x=np.minimum(x,end)
    if r.random()<.25: x=np.ceil(x)
    x=np.maximum(x,1e-3); return r,G,g,N,Z,x,c
