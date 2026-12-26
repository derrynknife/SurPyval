import collections,time
from common import *
from surpyval.recurrent import CrowAMSAADiscrete,LloydLipow
from surpyval.recurrent._stage_proof import prove_configurations,prove_line
rng=np.random.default_rng(601); r=collections.Counter(); t0=time.time(); tm=0
def crow(F,N,x,beta):
    u=np.r_[0,np.cumsum(N)]/N[0]
    f=np.exp(x)*(N[0]/N)*(u[1:]**beta-u[:-1]**beta)
    if np.any(f>1+1e-9): return -np.inf
    f=np.minimum(f,1); S=N-F
    return np.sum(np.where(F>0,F*np.log(np.where(f>0,f,1e-300)),0)+np.where(S>0,S*np.log1p(-np.where(S>0,np.minimum(f,1-1e-16),0)),0))
def lloyd(F,N,k,R,a):
    p=R-a/k; S=N-F
    if np.any(p<-1e-15) or np.any(p>1+1e-15) or a<0 or R>1: return -np.inf
    p=np.clip(p,0,1)
    return np.sum(np.where(S>0,S*np.log(np.where(S>0,np.maximum(p,1e-300),1)),0)+np.where(F>0,F*np.log(np.maximum(1-p,1e-300)),0))
def nm(f,starts): return max((minimize(lambda v:-f(v) if np.isfinite(f(v)) else 1e300,z,method="Nelder-Mead",options=dict(xatol=1e-10,fatol=1e-12,maxiter=2000)) for z in starts),key=lambda q:-q.fun)
while time.time()-t0<65:
    K=int(rng.integers(2,7)); N=rng.integers(1,rng.choice([4,12,40]),K).astype(float); p=np.clip(np.sort(rng.random(K))[::int(rng.choice([1,-1]))],0,1); F=rng.binomial(N.astype(int),p).astype(float)
    if rng.random()<.2: F[rng.integers(K)]=0
    if rng.random()<.2: j=rng.integers(K); F[j]=N[j]
    r["samples"]+=1
    try: m=CrowAMSAADiscrete.fit(F,N)
    except Exception as e: r["crow refused"]+=1; m=None
    f=lambda v:crow(F,N,min(v[0],0.) if v[0]<1e-9 else 1.,np.exp(np.clip(v[1],-20,12)))
    if m is not None:
        lam,be=m.params; here=crow(F,N,np.log(lam)+(be-1)*np.log(N[0]),be); b=nm(f,[(x0,l) for x0 in(-.1,-1,-3) for l in(-1.5,0,1)])
        r["crow "+m.maximum]+=1
        if -b.fun>here+1.2e-6: r["crow beaten"]+=1; print("CROW BEATEN",m.maximum,-b.fun-here,m.params,F,N,flush=True)
        t=time.time(); g,bt=prove_configurations(F,N,m.params); tm+=time.time()-t; r["crow proven" if g is not None else "crow better" if bt is not None else "crow open"]+=1
        if g is not None and -b.fun>here+1.2e-6: r["CROW FALSE"]+=1; print("CROW FALSE",F,N)
        for _ in range(2):
            q=m.params*np.exp(rng.normal(0,.03,2)); h=crow(F,N,np.log(q[0])+(q[1]-1)*np.log(N[0]),q[1])
            if h<here-1.6e-6:
                r["crow moved"]+=1
                if prove_configurations(F,N,q)[0] is not None: r["CROW FALSE MOVED"]+=1; print("CROW FALSE MOVED",here-h,F,N)
    k=np.arange(1.,K+1)
    try: m=LloydLipow.fit(F,N)
    except Exception as e: r["lloyd refused"]+=1; continue
    here=lloyd(F,N,k,*m.params); r["lloyd "+m.maximum]+=1
    best=max(nm(lambda v:lloyd(F,N,k,v[0],v[1]),[(.5,.1),(.9,.5),(.3,.05),(.99,.9)]).fun*-1,nm(lambda v:lloyd(F,N,k,v[0],0.),[(.5,),(.1,)]).fun*-1,nm(lambda v:lloyd(F,N,k,v[0],v[0]),[(.5,),(.1,)]).fun*-1,nm(lambda v:lloyd(F,N,k,1.,v[0]),[(.5,),(.1,)]).fun*-1)
    if best>here+1.2e-6: r["lloyd beaten "+m.maximum]+=1; print("LLOYD BEATEN",m.maximum,m.maximum_gap,best-here,m.params,F,N,flush=True)
    if m.maximum=="verified":
        q=m.params+rng.normal(0,.01,2); h=lloyd(F,N,k,*q)
        if np.isfinite(h) and h<here-1.6e-6:
            r["lloyd moved"]+=1
            if prove_line(F,N,k,q) is not None: r["LLOYD FALSE"]+=1; print("LLOYD FALSE",here-h,q,F,N)
print(dict(r),"crow proof %.2f s"%(tm/max(1,r["samples"])))
