import numpy as np, warnings, collections, time
import surpyval as sp
from surpyval.univariate.regression._measure_proof import *
warnings.simplefilter('ignore')
def roots1(Y,d,Z,w):
    n=len(Y);i,j=np.triu_indices(n,1); dz=Z[i,0]-Z[j,0]; k=dz!=0
    cuts=np.unique((Y[i]-Y[j])[k]/dz[k]); ends=np.r_[cuts[0]-1e3,cuts,cuts[-1]+1e3]; out=[]
    for c in cuts:
        if abs(buckley_james_step([c],Y,d,Z,w)[0])<1e-9: out.append(('cut',c))
    for a,b in zip(ends[:-1],ends[1:]):
        if b-a<1e-9: continue
        p,q=a+(b-a)*.25,a+(b-a)*.75
        fp,fq=(buckley_james_step([v],Y,d,Z,w)[0] for v in(p,q)); s=(fq-fp)/(q-p)
        if abs(s)<1e-12:
            if abs(fp)<1e-12: out.append((a,b))
        elif a<p-fp/s<b: out.append(p-fp/s)
    return out
C=collections.Counter(); T=time.time(); bad=[]
for seed in range(3000):
    if time.time()-T>30: break
    rng=np.random.default_rng(10000+seed); n=int(rng.integers(5,20))
    x=np.round(rng.lognormal(0,1,n)+.05,3); Z=rng.normal(size=n)[:,None]; c=(rng.random(n)<.4).astype(int)
    if c.all(): continue
    Y=np.log(x);d=(c==0)*1.; w=np.ones(n); R=roots1(Y,d,Z,w)
    m=sp.BuckleyJames.fit(x,Z,c=c); r=root_beside(m)
    near=[v for v in R if not isinstance(v,tuple) and abs(v+m.beta[0])<1e-3]
    C[(min(len(R),3),r.there,bool(near),m.converged)]+=1
    if r.there!=bool(near): bad.append((seed,R,m.beta,r))
print(C); print(bad[:6])
for n in (50,200):
    k=collections.Counter()
    for s in range(60):
        rng=np.random.default_rng(s); Z=rng.normal(size=(n,2)); t=np.exp(Z@[.5,-.3]+rng.normal(size=n)); cc=rng.exponential(3,n)
        m=sp.BuckleyJames.fit(np.minimum(t,cc),Z,c=(t>cc).astype(int)); r=root_beside(m); k[r.there,m.converged]+=1
    print(n,k)
