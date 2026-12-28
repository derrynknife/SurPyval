# Beta: the work each proof takes, in millions of entries
import warnings,time; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp, sys
from surpyval.univariate.parametric.fitters import windowed_check as w, windowed_proof as p, windowed_natural as q
s=[0]
def c(e): s[0]+=e
p.spend=q.spend=c
for n in map(int,sys.argv[1].split(",")):
    r=np.random.default_rng([107,n]); x=r.gamma(2.5,1,n)*3; x=x/(x+8); m=sp.Beta.fit(x,tl=x*r.uniform(0,.8,n)); s[0]=0; t=time.time(); a=w.check_in_windows(m).status; print(n,a,"%.1fM %.0fs"%(s[0]/1e6,time.time()-t),flush=True)
