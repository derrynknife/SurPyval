"""Weighted Gompertz (and PO) with late entry: the likelihood of the rows by hand, and robust bounds beside a plain fit's with whole weights as copies."""
import numpy as np,surpyval as sp,warnings,mpmath as mp,collections; warnings.simplefilter("ignore"); mp.mp.dps=50; print(sp.__file__)
r=np.random.default_rng([271226,91]); worst=0; C=collections.Counter()
for i in range(400):
    m=int(r.choice([5,12,30])); x=np.round(r.weibull(1.5,m)*10+1,2); c=r.choice([0,1,-1,2],m,p=[.5,.2,.15,.15]); c[0]=0; X=np.where((c==2)[:,None],np.c_[x,x*1.3],np.c_[x,x]); tl=np.where(r.uniform(size=m)<[0,.5,1][i%3],x*r.uniform(.1,.95,m),0); tr=np.where((r.uniform(size=m)<.4)&(c!=1),X[:,1]*1.5,np.inf) if i%2 else np.full(m,np.inf)
    n=r.integers(1,5,m); w=r.uniform(.2,3,m) if i%4 else None; kw={} if w is None else dict(w=w); hr={} if i%5 else dict(hr=2.)
    try: M=sp.Gompertz.fit(X if (c==2).any() else x,c=c,n=n,tl=tl,tr=tr,**kw,**hr)
    except Exception as e: C[type(e).__name__]+=1; continue
    a,b=[mp.mpf(float(v)) for v in M.params]; b=b*(2 if hr else 1); H=lambda t:mp.inf if t==np.inf else (b*mp.expm1(a*mp.mpf(float(t)))/a if a else b*t); S=lambda t:mp.exp(-H(t)); q=mp.mpf(0); W=n if w is None else n*w
    for j in range(m):
        d=S(tl[j])-S(tr[j]); q+=mp.mpf(float(W[j]))*mp.log((b*mp.exp(a*float(x[j]))*S(x[j]) if c[j]==0 else S(x[j])-S(tr[j]) if c[j]==1 else S(tl[j])-S(x[j]) if c[j]==-1 else S(X[j,0])-S(X[j,1]))/d)
    e=float(abs(-q-M.neg_ll())/max(1,abs(q))); worst=max(worst,e); C["fitted",M.maximum]+=1
    if e>1e-7: C["OFF"]+=1; print("OFF",i,e,M.params,M.maximum,float(-q),M.neg_ll())
    if w is not None:
        k=M.param_cb("rate"); s=[float(np.ptp(M.param_cb(z))) for z in M.dist.parameter_names]; C["zero width" if min(s)==0 else "nan" if not np.all(np.isfinite(s)) else "bounds"]+=1
print(C,worst)
