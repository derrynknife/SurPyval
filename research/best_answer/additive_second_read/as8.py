# right-truncated samples: label, estimate, warnings and errors, for two trees. seeds first
import warnings,numpy as np,surpyval as sp,sys,pickle,time
o={}; end=time.time()+float(sys.argv[4]); F=("Weibull","Gompertz","Rayleigh","LogNormal","Gamma","LogLogistic")
for s in range(int(sys.argv[2]),10**6,int(sys.argv[3])):
    if time.time()>end: break
    r=np.random.default_rng([112,s]); n=int(r.choice([4,6,8,12,20,40])); q=int(r.integers(1,3)); Z=r.integers(0,2,(n,q)).astype(float)
    if s%5==0: Z=np.round(r.uniform(0,2,(n,q)),2)
    lim=10**r.uniform(0,2); u=r.random(n)**(1/r.choice([.8,1.,2.,4.])); tr=lim*(np.ones(n) if s%2 else r.uniform(.5,1.5,n)); x=np.round(tr*u*.98+.01*lim,4)
    d=dict(tr=tr); 
    if s%3==0: d["tl"]=x*r.uniform(0,.5,n)
    for nm in F[(s//7)%2::2]:
        t=time.time()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try: m=sp.AH(getattr(sp,nm)).fit(x,Z=Z,**d); v=(float(m.neg_ll()),str(m.maximum),np.asarray(m.params).tolist())
            except Exception as e: v=(None,type(e).__name__,str(e)[:200])
        o[s,nm]=(v,[str(i.message)[:160] for i in w],time.time()-t,n); 
    pickle.dump(o,open(sys.argv[1],"wb"))
