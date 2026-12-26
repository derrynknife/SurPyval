import numpy as np,warnings,surpyval as sp,sys
Gz=sp.Gompertz
for s in map(int,sys.argv[1:]):
    r=np.random.default_rng([9150,s]); G=[8,25][s%2]; n=G*3; a=[.1,.02,-.03,1.][s%4]; u=r.gamma(2,.5,G)[np.repeat(np.arange(G),3)]; Z=r.normal(size=(n,1)); E=r.exponential(1,n)/(.05*u*np.exp(.4*Z[:,0])); arg=1+a*E; y=np.where(arg>0,np.log(np.maximum(arg,1e-300))/a,200.); far=[100.,300.,2000.][s%3]; x=far+np.minimum(y,200.); q=np.quantile(x,.85); c=(x>q).astype(int); x=np.minimum(x,q)
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        for sh in (0.,far):
            try: m=sp.PH(Gz).fit(x-sh,Z=Z,c=c,tl=far-sh+(x-far)*.3); print(s,"shift",sh,-m.neg_ll(),m.maximum,m.params)
            except Exception as e: print(s,"shift",sh,type(e).__name__,str(e)[:400])
