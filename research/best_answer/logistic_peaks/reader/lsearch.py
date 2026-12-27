"""The quicker search beside the one before it: same peaks, same likelihood.  FIRST LAST"""
import sys,time,numpy as np,surpyval as sp
from surpyval.univariate.parametric.fitters import _logistic_peaks as P,_lp_old as O
np.seterr(all="ignore"); n=dict(sets=0,none=0,same=0,lost=0,gained=0,toplost=0); off=0.; big=[];T=[0,0]
for s in range(int(sys.argv[1]),int(sys.argv[2])):
    r=np.random.default_rng([s,141]); m=int(r.choice([4,8,20,60,200],p=[.3,.3,.2,.15,.05])); x=np.exp(r.uniform(-3,6,m)) if r.random()<.5 else np.exp(r.normal(0,.5,m)); c=r.choice([-1,0,1,2],m) if r.random()<.6 else np.zeros(m,int)
    X=np.c_[x,np.where(c==2,x*(1+10.**-r.uniform(0,5,m)),x)]
    D=dict(x=X,c=c,n=np.round(10**r.uniform(0,r.choice([.3,4]),m)),tl=np.where(r.random(m)<.7,x*(1-10**r.uniform(-3,0,m)),0.),tr=np.where(r.random(m)<.5,X[:,1]*(1+10**r.uniform(-3,1,m)),np.inf))
    try: A=P.ages_of(sp.LogLogistic,sp.SurpyvalData(**D))
    except Exception: A=None
    if A is None: n["none"]+=1; continue
    n["sets"]+=1
    b,a=np.exp(r.uniform(-6,8,300)),r.uniform(-1,1,300)*400; u,v=P.likelihood(A,b,a),O.likelihood(A,b,a); k=np.isfinite(u)|np.isfinite(v)
    d=np.abs(u-v)[k]/np.maximum(1,np.abs(v[k])); off=max(off,float(np.max(d,initial=0)) if not np.isnan(d).any() else 9e9)
    t=time.time(); p=P.every_peak(A); T[0]+=time.time()-t; t=time.time(); q=O.every_peak(A); T[1]+=time.time()-t
    near=lambda w,L: any(abs(w[1]-z[1])<1e-6*max(1,abs(w[1])) and np.allclose(w[0],z[0],rtol=1e-3) for z in L)
    l=[w for w in q if not near(w,p)]; g=[w for w in p if not near(w,q)]
    n["lost"]+=len(l); n["gained"]+=len(g); n["same"]+=not l and not g
    if l or g: big.append((s,m,len(q),len(p),[round(float(w[1]-q[0][1]),6) for w in l] if q else None,[round(float(w[1]-(q or p)[0][1]),6) for w in g]))
    n["toplost"]+=bool(q) and (not p or p[0][1]<q[0][1]-1e-6*max(1,abs(q[0][1])))
print(n,"likelihood off",off,"seconds new, old",T); print(*big[:15],sep="\n")
