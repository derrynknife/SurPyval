import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
# as it is; by the ladder of observed counts (a window that says nothing, tl=-1e6, sends it there); the bootstrap
N=1000; out={}
for q in(0.,.3,.6):
  for insp in(1.,3.):
    hit=np.zeros((2,2)); wid=np.zeros((2,2)); Tm=(4.,8.) if insp==1. else (3.,9.)
    for s in range(N):
        g=np.random.default_rng(5000+s); life=10*g.weibull(2.,60); w=np.where(g.random(60)<q,g.uniform(0,4,60),20.); c=(life>w).astype(int); lo=insp*np.floor(life/insp); X=np.where(c[:,None]==1,np.column_stack([w,w]),np.column_stack([lo,lo+insp])); cc=np.where(c==1,1,2)
        for j,k in enumerate(({},dict(tl=np.full(60,-1e6)))):
            b=sp.Turnbull.fit(x=X,c=cc,**k).cb(list(Tm)); 
            for i,t in enumerate(Tm):
                S=np.exp(-(t/10)**2.); hit[j,i]+=np.nanmin(b[i])<=S<=np.nanmax(b[i]); wid[j,i]+=np.ptp(b[i])
    print(f"withdrawn before 4: {q:.0%}, inspected every {insp:g}: ages {Tm}: coverage now {hit[0]/N}, by observed counts {hit[1]/N}, widths {np.round(wid/N,3).tolist()}",flush=True)
