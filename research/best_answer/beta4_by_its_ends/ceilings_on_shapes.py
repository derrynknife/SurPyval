import sys,warnings,time;warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
from scipy.stats import chi2
from surpyval.univariate.parametric import _beta4_region as B
from ceilings_cells import Cells
i,k,N=map(int,sys.argv[1:]);tot={}
for s in range(i,N,k):
    r=np.random.default_rng([2522,s]);n=int(r.integers(5,41));sc=1.;r.integers(-6,7);p,q=10**r.uniform(.05,.9,2)
    x=2+8*r.beta(p,q,n);h=int(r.integers(4));fx=[{},{"a":2.},{"b":10.},{"a":2.,"b":10.}][h]
    if h==3: continue
    try:m=sp.Beta4.fit(x,**({"fixed":fx} if fx else {}))
    except Exception:continue
    if m.maximum=="no finite maximum":continue
    c=float(chi2.isf(float(r.choice([.2,.1,.05,.01])),1))
    with np.errstate(all="ignore"): got=B._made(m,c)
    if got is None or not got[0].ok: continue
    R=got[0]; y=(x-x.min())/np.ptp(x); est=np.exp(R.at)
    for which in(0,1):
        C=Cells(np.sort(y if which==0 else 1-y),np.ones(n)); box=[R.box[0],R.box[1]]
        for j in(2,3):
            if j in R.held: box[j-2]=(R.at[j],R.at[j])
        if which: box=box[::-1]
        for sg in(-1.,1.):
            with np.errstate(all="ignore"): u=R.extreme(B._parameter(which),sg)
            if u is None: res="no place"; print(s,n,h,round(c,2),"ab"[which],sg,res); tot[res]=tot.get(res,0)+1; continue
            g=np.exp(u[which]); A=g+1e-6*(g-est[which])
            t=time.time()
            with np.errstate(all="ignore"): res,done,at,hist=C.run(A,box,R.level)
            tot[res]=tot.get(res,0)+1
            print(s,n,h,round(c,2),"ab"[which],sg,"%.4g"%g,res,done,"%.2fs"%(time.time()-t),at if at else "",len(hist),flush=True)
print(tot)
