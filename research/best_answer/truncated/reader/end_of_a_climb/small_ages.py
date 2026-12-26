""""None" in shut windows whose ages are nearly all next to 0: is the bound the
code allows, 8 sqrt(missing/least), above the slope's error where a step off the
top promises `missing`?  Exact slopes by group, 40 digits not needed: the step
is taken large (promise 1e-8) and the ratio read."""
import numpy as np, surpyval.utils.windowed_maximum_proof as W
from surpyval.utils.windowed_maximum_proof import Seen
np.seterr(all="ignore"); w=0; INF=np.inf; mx=[]
for seed in range(4000):
    r=np.random.default_rng([seed,91]); m=6; sc=10.**-r.uniform(0,4,m); l=sc*r.random(m)*r.integers(0,2,m); R=np.where(r.random(m)<.6,np.minimum(l+sc*r.random(m)+1e-6,1),1.); R[0]=1.
    eta=r.normal(size=m)*10**r.uniform(-1,4,m); n=10**r.uniform(-2,3,m); s=.5*(l+R); S=Seen(s,s,l,R,np.eye(m),n,1e-10,0.)
    op=r.random(m)<.2; R=np.where(op,INF,R); eta=np.where(op,abs(eta),eta); S=S._replace(r=R)
    _,mean,sq,var=W._tilted(S,eta); g=n*var; 
    var2=[]
    for i in range(m):
        # var and cov(v,v^2) by the change of the mean square
        h=1e-4/np.sqrt(var[i]); a=eta.copy();a[i]+=h; b=eta.copy();b[i]-=h; var2.append(n[i]*.5*(W._tilted(S,a)[2][i]-W._tilted(S,b)[2][i])/(2*h))
    D=np.sqrt(np.sum(np.array(var2)**2/g)); size=.5*np.sum(n*(sq+mean**2*0)); mx.append((D/size*np.sqrt(min(1,n.min())),seed,size))
mx.sort(reverse=True); print("largest D sqrt(least)/size",mx[:3],"(2 sqrt 2 = 2.83 is proven)")
