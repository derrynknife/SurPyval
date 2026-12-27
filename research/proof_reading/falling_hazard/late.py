"""The issue's 75 units made n: a fifth in the data only as they failed between about 60 and 65 (or, share 1, every unit so)."""
import sys,time,resource,numpy as np,warnings,surpyval as sp
n=int(sys.argv[1]); link=sys.argv[2]; share=float(sys.argv[3]); r=np.random.default_rng([289,n]); k=int(n*share); m=n-k; Z=r.normal(size=n)
left=1+.3*np.log(r.random(m))/(.2*np.exp(.4*Z[:m])); life=np.where(left>0,np.log(np.maximum(left,1e-300))/-.3,np.inf); end=r.uniform(5,15,m)
a=r.uniform(58,62,k); late=a+np.log(1-r.random(k)*(1-np.exp(-1.5)))/-.3; x=np.r_[np.minimum(life,end),late]; c=np.r_[life>end,np.zeros(k)].astype(int); tl=np.r_[np.zeros(m),a]; tr=np.r_[np.full(m,np.inf),a+5]; t=time.time()
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    try: q=getattr(sp,link)(sp.Gompertz).fit(x,Z=Z[:,None],c=c,tl=tl,tr=tr); s=(getattr(q,"maximum",None),np.round(q.params,5).tolist(),float(q.neg_ll()))
    except BaseException as e: s=(type(e).__name__,str(e)[:200])
print(n,link,share,"fit",round(time.time()-t,1),"s, most memory",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,"MB",s,[str(v.message)[:70] for v in w])
