# one_step(...).unbeaten against 60 digits, with one row's weight tuned until a cell's slope is next to the total
import sys,time,warnings,numpy as np,mpmath as mp,collections
from surpyval.univariate.parametric._edge_laws import one_step
from surpyval.univariate.parametric._maximum_exists import Ranges
np.seterr(all="ignore"); mp.mp.dps=60; rng=np.random.default_rng([14,int(sys.argv[1])]); t0=time.time(); C=collections.Counter(); worst=0
def truth(first,end,w,last):     # numbers of ages: 0 below, last+1 none
    W=[mp.mpf(float(x)) for x in w]; failed=end<=last; m=int(end[failed].min())
    if first[failed].max()>m: return None
    s=lambda k:mp.fsum(x for x,q in zip(W,k) if q)
    a=s(failed&(end==m)&(first<m));b=s(failed&(first==m));c=s(failed&(first<m)&(end>m));d=s(~failed&(first==m));e=s(~failed&(first>m)); n=s(first==first)
    if b==0:
        v=a/(a+d); q=c/(c+e) if c+e>0 else v
        if v>q: v=q=(a+c)/(a+c+d+e)
    else:
        def part(q): h=(a+b+(a+d)*q)/2; return a/(h+mp.sqrt(h*h-a*(a+b+d)*q))
        if e==0: q=mp.mpf(1)
        else:
            lo,hi=mp.mpf(10)**-30,1-mp.mpf(10)**-30; g=lambda q:(b/(1-part(q))+c)/q-e/(1-q)
            for _ in range(190):
                z=(lo+hi)/2
                if g(z)>0: lo=z
                else: hi=z
            q=(lo+hi)/2
        v=part(q)*q
    P=[(q-v if f==m else v if g_==m else q) if fl else (1 if f<m else 1-v if f==m else 1-q) for f,g_,fl in zip(first,end,failed)]
    sl=[mp.fsum(x/p for x,p,f,g_ in zip(W,P,first,end) if f<=k<g_) for k in range(last+1)]
    return n,sl,m
def run(first,end,w,last):
    st=np.where(first==0,-np.inf,first.astype(float)); en=np.where(end>last,np.inf,end.astype(float))
    return one_step(Ranges(st,en,w,np.isfinite(en)),1e-12)
while time.time()-t0<50:
    last=int(rng.integers(2,5)); k=int(rng.integers(3,8)); first=rng.integers(0,last+1,k); end=np.array([int(rng.integers(f+1,last+2)) for f in first]); keep=~((first==0)&(end==last+1)); first,end=first[keep],end[keep]
    if not (end<=last).any(): continue
    u=np.unique(np.r_[first,end]); u=u[(u>0)&(u<=last)]
    if len(u)!=last: continue
    whole=rng.random()<.5; w=rng.integers(1,30,len(first)).astype(float) if whole else np.exp(rng.normal(size=len(first))*rng.choice([.5,2,5]))
    T=truth(first,end,w,last)
    if T is None: continue
    todo=[w]
    if not whole:
        j=int(rng.integers(len(w)))   # tune one weight
        def h(x): z=w.copy(); z[j]=x; n,sl,m=truth(first,end,z,last); return max(sl)/n-1
        xs=w[j]*np.geomspace(1e-3,1e3,13); hs=[h(x)>mp.mpf(10)**-40 for x in xs]; i=[i for i in range(12) if hs[i]!=hs[i+1]]
        if i:
            lo,hi=xs[i[0]],xs[i[0]+1]; a=hs[i[0]]
            for _ in range(52):
                z=np.sqrt(lo*hi)
                if (h(z)>mp.mpf(10)**-40)==a: lo=z
                else: hi=z
            for f in (0,1e-15,1e-13,1e-11,1e-10,1e-9,1e-8,1e-6): 
                for sg in(1,-1): z=w.copy(); z[j]=(hi if a else lo)*(1+sg*f); todo.append(z)
    else:
        big=w*float(10**rng.integers(3,13)); 
        for q in range(6): todo.append(big+rng.integers(-1,2,len(w)))
    for z in todo:
        n,sl,m=truth(first,end,z,last); ex=max(sl)/n-1; true=ex<=mp.mpf(10)**-40; s=run(first,end,z,last); C["whole" if whole else "weights","unbeaten truly" if true else "beaten truly","said unbeaten" if s.unbeaten else "not refused"]+=1
        if s.unbeaten and not true and ex>worst: worst=ex; bad=(first.tolist(),end.tolist(),z.tolist(),mp.nstr(ex,5))
print(sys.argv[1]); [print(" ",*k,v) for k,v in sorted(C.items())]; print("  worst wrong refusal",mp.nstr(worst,5),bad if worst else "")
