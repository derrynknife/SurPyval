import time,numpy as np
exec(open('bounds.py').read().split("s=0\nwhile")[0].replace("which=sys.argv[1]","which='gg'"))
from surpyval.univariate.parametric import _power_law_limit as P
T=time.time(); s=0; t=b=0; least=np.inf
while time.time()-T<45:
    s+=1; g=data(s)
    if g is None: continue
    R,rng=g
    for M in (R,R.mirrored()):
        c=G.cut_off(M,G.GENERALIZED_GAMMA)
        if c is None or not c.settled>0: continue
        k=c.settled*np.r_[1-1e-9,.9,.7,.5,.2,.05,.01]; q=k**-.5; h=k*np.log(np.maximum(c.share,1e-300) if c.share>0 else k); a,r=G._near_the_cut(M,q,np.ones(7),np.zeros(7),(c,None))
        pk=climb(G._LAW,M,q,a,r,300); v=pk.value-pk.error; v=v[np.isfinite(v)]
        if not len(v): continue
        t+=len(v); room=c.value-v
        b+=int(np.sum(room<-1e-9*max(1,abs(c.value)))); least=min(least,room.min())
print('small shapes below the best power law: tried',t,'broken',b,'least room',least,'samples',s)
