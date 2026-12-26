# _never_rises by itself: where it says that r dB/dr <= 0 from the arc on, is it so at sampled angles and distances?
import sys,time,collections,numpy as np
from surpyval.univariate.regression import _baseline_cover as c, _baseline_curves as k
np.seterr(all="ignore"); rng=np.random.default_rng(int(sys.argv[1])); t0=time.time()
keys=list(k._SIDES); T=collections.Counter(); W=collections.Counter(); O=collections.Counter(); ex={}
i=0
while time.time()-t0<45:
    link,law=keys[i%len(keys)]; i+=1; m=int(rng.integers(2,7)); y=np.sort(rng.normal(size=m)); kind=rng.integers(0,3,m); kind[rng.integers(m)]=c.EXACT
    n=np.where(rng.random(m)<.4,rng.integers(1,20,m),1).astype(float)
    try: p=c.Problem(link,law,y,rng.normal(size=(m,1)),kind,n)
    except Exception as e: print(e); break
    m=len(p.y); B=200
    if link=="hazard": s=np.where(p.kind==c.EXACT,1-np.exp(rng.normal(size=(B,m))*1.5),np.where(p.kind==c.RUNNING,-np.exp(rng.normal(size=(B,m))*1.5),rng.random((B,m))))
    else: s=np.where(p.kind==c.EXACT,2*rng.random((B,m))-1,np.where(p.kind==c.RUNNING,-rng.random((B,m)),rng.random((B,m))))
    a=rng.random(B)*np.pi; b=np.minimum(a+np.pi/24*rng.random(B),np.pi); r0=np.exp(rng.uniform(-.5,4,B))
    lo,hi=p.arcs(a,b); lo,hi=lo*r0[:,None],hi*r0[:,None]
    N=np.broadcast_to(p.n,s.shape); ok=p._never_rises(lo,hi,s,N); od=p._falls_by_order(lo,hi,s*N)
    for j in np.flatnonzero(ok):
        ph=np.linspace(a[j],b[j],9)[:,None,None]; r=(r0[j]*np.r_[1,1.02,1.1,1.3,2,4,10])[None,:,None]
        v=r*(np.sin(ph)*p.y+np.cos(ph)); q=p.curve.at(v); D=p.failures+np.sum(p.exact*v*q.lam_slope+N[j]*s[j]*v*q.slope,-1)
        D=D[np.all(np.abs(v)<60,-1)]
        if not D.size: continue
        T[link,law]+=1; g=np.max(D)
        if g>1e-7*(1+p.failures):
            W[link,law]+=1; O[link,law]+=bool(od[j])
            if g>ex.get((link,law),(0,))[0]: ex[link,law]=(float(g),p.y.tolist(),p.kind.tolist(),p.n.tolist(),s[j].tolist(),float(a[j]),float(b[j]),float(r0[j]),bool(od[j]))
print(sys.argv[1],*[(q,"said",T[q],"wrong",W[q],"by order",O[q]) for q in keys],sep="\n  ")
for q in ex: print(q,ex[q])
