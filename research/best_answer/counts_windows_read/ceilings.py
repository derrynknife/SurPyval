"""Each ceiling by itself against members inside its cell (at 60+ digits only where it comes near)."""
import sys,time,numpy as np, mpmath as mp
from ref import loglik
from surpyval.univariate.parametric import _negative_binomial_windows as nbw
part=int(sys.argv[1]); rng=np.random.default_rng([772,part]); t0=time.time()
cnt={}; near={}; bad=[]
while time.time()-t0<50:
    L=int([4,12,60,300][part%4]); k=int(rng.integers(1,8))
    low=np.where(rng.random(k)<.5,rng.integers(1,L+1,k),0).astype(float)
    high=np.where(rng.random(k)<rng.choice([0,.5,1]),low+rng.integers(1,L+1,k),np.inf)
    y=np.minimum(low+rng.integers(0,L+1,k),high); kind=rng.random(k)
    first=np.where(kind<.3,low,y); last=np.where((kind>.3)&(kind<.6),high,y)
    n=np.where(rng.random(k)<.1,1000.,rng.integers(1,5,k)).astype(float)
    if not np.any(((first>low)|(last<high))&np.isfinite(last)): continue
    R=nbw._Rows(first,last,low,high,n)
    m=60; u0=rng.uniform(-8,np.log(L)+1,m); v1=-np.exp(rng.uniform(-9,1.5,m))
    u1=u0+np.exp(rng.uniform(-7,1.5,m)); v0=v1*(1+np.exp(rng.uniform(-7,2,m)))
    u0[:15]=-np.inf; v0[10:25]=-np.inf; u1[25:30]=np.inf; v1[30:45]=0; v1[0:5]=0
    c=np.column_stack([u0,u1,v0,v1]); fin=np.isfinite(u1); ins=fin&(R.all_far|(v1<0))
    ce={"rough":(R.rough(c),np.ones(m,bool))}
    def put(name,f,some):
        x=np.full(m,np.inf)
        if np.any(some): x[some]=f(c[some])
        ce[name]=(x,some)
    put("fine",lambda z:R.fine(z)[0],ins)
    if R.ended is not None: put("ended",lambda z:R.ended.fine(z)[0],fin)
    if R.early: put("corner",R.corner,fin)
    for it in range(20):
        s=rng.random((2,m)); g=rng.random((2,m)); s=np.where(g<.25,0.,np.where(g<.5,1.,s))
        lu=np.where(np.isinf(u0),u1-rng.choice([1,8,60]),u0); lv=np.where(np.isinf(v0),v1-rng.choice([1,8,30]),v0)
        hu=np.where(np.isinf(u1),lu+rng.choice([1,5]),u1)
        U=lu+s[0]*(hu-lu); V=np.minimum(lv+s[1]*(v1-lv),-np.exp(-rng.uniform(0,30)))
        V=np.where(V<lv,lv,V)
        val,off=R.at(U,V)
        for nm,(t,some) in ce.items():
            ok=some&np.isfinite(val)&np.isfinite(t); cnt[nm]=cnt.get(nm,0)+int(ok.sum())
            gap=np.where(ok,t-val,np.inf); near[nm]=min(near.get(nm,9),gap.min())
            for i in np.flatnonzero(gap<-off):
                with mp.workdps(80): ex=loglik(list(zip(first,last,low,high,n)),mp.exp(mp.mpf(float(U[i]))),mp.exp(mp.mpf(float(V[i]))))
                if ex is not None and ex>mp.mpf(float(t[i])): bad.append((nm,float(ex-mp.mpf(float(t[i]))),float(off[i]),c[i].tolist(),U[i],V[i],list(zip(first,last,low,high,n))))
print("part",part,"checked",cnt,"least gap",{k:float(v) for k,v in near.items()},"exceeded",len(bad))
bad.sort(key=lambda z:-z[1])
for b in bad[:4]: print("  BAD",repr(b))
