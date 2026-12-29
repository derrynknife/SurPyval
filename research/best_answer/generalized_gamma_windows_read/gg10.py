import warnings,numpy as np,surpyval as sp; r=np.random.default_rng([156,0])
for k in(10,40,100):
    y=np.exp(r.normal(2,.45,200)); y=np.round(y[(y>3)&(y<20)][:40],2); q=np.round(np.exp(r.normal(2,.45,k)),2); at=np.round(np.exp(r.normal(2,.3,k)),2); c=np.r_[np.zeros(40),np.where(q>at,1,-1)].astype(int)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); m=sp.GeneralizedGamma.fit(np.r_[y,at],c=c,t=np.c_[np.r_[[3.]*40,[0.]*k],np.r_[[20.]*40,[np.inf]*k]]); print(k,m.maximum,-m.neg_ll(),m.params,[str(i.message)[:260] for i in w],flush=True)
