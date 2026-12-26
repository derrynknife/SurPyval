"""How far off is the slope at the point that _top takes for the top?
Groups with a law of their own, so that the best flat law is known exactly:
failures over time watched (late entry), or one number per window (_ended).
python top.py KIND FIRST LAST"""
import sys,numpy as np,mpmath as mp
import surpyval.utils.windowed_maximum_proof as W
from surpyval.utils.windowed_maximum_proof import Seen
np.seterr(all="ignore"); mp.mp.dps=40; INF=np.inf
kind=sys.argv[1]; worst=[]; told=none=0; wrong=0
log=[]; o=W._top
def spy(f,k):
    top=o(f,k)
    if top is not None and top.size>1:
        v,s,b=f(top); lam=np.linalg.eigvalsh(-b)[0]/np.trace(-b); log.append((float(s@np.linalg.solve(-b,s)),lam,top.size))
    else: log.append((np.nan,np.nan,0))
    return top
W._top=spy
for seed in range(int(sys.argv[2]),int(sys.argv[3])):
    rng=np.random.default_rng([seed,71]); G=int(rng.integers(3,6)); m=int(rng.choice([2,4,30])); apart=2.**-rng.integers(8,27)
    base=np.round(rng.normal(size=(G,G)),1); base[:,0]=1
    X=base.copy(); X[1]=X[0]+apart*np.r_[0,np.round(rng.normal(size=G-1),1)]
    if G>4 and rng.random()<.5: X[2]=X[0]+apart*np.r_[0,np.round(rng.normal(size=G-1),1)]
    g=np.repeat(np.arange(G),m); N=g.size; n=np.round(10**rng.uniform(0,rng.choice([.1,2,5]),N))
    s=np.round(rng.random(N)**rng.choice([1,3]),3)+.005; s/=s.max(); l=np.round(s*rng.random(N),3)*.95
    failed=rng.random(N)<rng.choice([1.,.6])
    if np.any(s<=l): continue
    for j in range(G): failed[np.flatnonzero(g==j)[0]]=True
    if kind=="window": failed[:]=True
    r=np.full(N,INF); 
    if kind=="window": r=np.round(s+rng.random(N)*(1-s),3)+.002
    S=Seen(s,np.where(failed,s,INF),l,r,X[g],n,1e-10,0.)
    if kind!="window":
        D=np.bincount(g,n*failed,G); T=np.bincount(g,n*(s-l),G); rate=[mp.mpf(float(D[j]))/mp.fsum(mp.mpf(float(n[i]))*(mp.mpf(float(s[i]))-mp.mpf(float(l[i]))) for i in np.flatnonzero(g==j)) for j in range(G)]
        up=dn=mp.mpf(0)
        for i in range(N):
            q=rate[g[i]]; a,b=mp.mpf(float(s[i])),mp.mpf(float(l[i])); w=float(n[i])
            if kind=="cloglog": up+=w*a*failed[i]; dn+=w*q*(a*a-b*b)/2
            else:
                if failed[i]: up+=w*(a/q+1/q**2)
                dn+=w*((a*a-b*b)/2+(a-b)/q)
        true=float((up-dn)/(up+dn)); 
        top=W._flat_cloglog(S) if kind=="cloglog" else W._flat_probit(S)
        if top is None or top[1] is None: none+=1; continue
        got=W._slope(S,kind,top[1])[0]
        L=log[-1] if kind=="cloglog" else max(log[-5:],key=lambda t:-1 if np.isnan(t[0]) else t[0])
    else:
        up=dn=mp.mpf(0)
        for j in range(G):
            I=np.flatnonzero(g==j)
            def mom(e,i):
                a,b=mp.mpf(float(l[i])),mp.mpf(float(r[i])); h=b-a
                if abs(e*h)<mp.mpf(10)**-12: return (a+b)/2,(a*a+a*b+b*b)/3
                E=mp.exp(-e*h); Z=(1-E)/e; m1=(1/e-h*E/(1-E)); m2=(2/e**2-(h*h+2*h/e)*E/(1-E)); return a+m1,a*a+2*a*m1+m2
            F=lambda e: mp.fsum(float(n[i])*(mom(e,i)[0]-mp.mpf(float(s[i]))) for i in I)
            lo,hi=mp.mpf(-1),mp.mpf(1)
            while F(hi)>0 and hi<1e6: hi*=2
            while F(lo)<0 and lo>-1e6: lo*=2
            for _ in range(110):
                c=(lo+hi)/2
                if F(c)>0: lo=c
                else: hi=c
            for i in I: up+=float(n[i])*mom(lo,i)[1]; dn+=float(n[i])*mp.mpf(float(s[i]))**2
        true=float((up-dn)/(up+dn))
        keep={}; f0=W._tilted
        way=W._ended(S); L=log[-1]
        if way is None: none+=1; continue
        # its slope again, at its top
        got=None
        import types
        k=TOP[-1] if False else None
    if kind=="window":
        # (recompute: _ended does not return its slope)
        got=SL[-1] if False else (1 if way.rises else -1 if way.top else 0)
        told+=1
        if got*true<0 : wrong+=1; print("WRONG SIDE",seed,true,got,L)
        continue
    told+=1; err=abs(got-true); worst.append((err,seed,true,got,L,N,float(n.max()),apart))
    if err>1e-8: wrong+=1
worst.sort(reverse=True)
print(kind,"answered",told,"none",none,"off by more than 1e-8 (window: wrong side):",wrong)
for w in worst[:4]: print("  off %.2g seed %d true %.6g got %.6g gain/least/size %s N %d weight %g apart %.2g"%w)
