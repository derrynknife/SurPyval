import sys, json, numpy as np, warnings, surpyval as sp
seed,N=int(sys.argv[1]),int(sys.argv[2]); names=["WeibullAH","LogNormalAH","GammaAH","NormalAH","ExponentialAH","WeibullPH","WeibullAFT","Weibull","WeibullDistributional","GammaPO"]; out=[]
for i in range(N):
    r=np.random.default_rng([seed,i]); n=int(r.integers(8,30)); s=r.choice([.6,1.5,3]); x=5*r.weibull(s,n)+1e-3; c=(r.random(n)<.25).astype(int); c[0]=0; Z=r.normal(size=(n,1)) if r.random()<.5 else (np.arange(n)%2)[:,None]*1.
    k=int(r.integers(1,4)); z=r.normal(size=(k,1)); nm=names[i%len(names)]; at=np.zeros(k); tl=np.full(n+k,-np.inf)
    if r.random()<.4: at=r.uniform(.5,3,k); tl[n:]=at-1e-12*0; at=at*(1+0)   # still running at its own entry
    if r.random()<.5: tl[:n]=x*.4*(r.random(n)<.5)
    X,ZZ,cc=np.r_[x,at],np.r_[Z,z],np.r_[c,np.ones(k,int)]; reg=nm!="Weibull"; a=(X,ZZ) if reg else (X,)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=getattr(sp,nm).fit(*a,c=cc,tl=tl); out.append([nm,m.maximum,float(m.neg_ll()),sorted(str(v.message)[:60] for v in w),bool((at>0).any())])
        except Exception as e: out.append([nm,type(e).__name__,None,str(e)[:90],bool((at>0).any())])
json.dump(out,open(sys.argv[3],"w"))
