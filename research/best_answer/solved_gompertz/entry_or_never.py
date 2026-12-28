import time,warnings
import numpy as np, surpyval as s
from surpyval.univariate.parametric.fitters import solved_peaks as P, _one_curve as C, _curve_ceiling as K
from surpyval.univariate.parametric.fitters.windowed_gompertz import _at_entry
warnings.simplefilter('ignore')
from collections import Counter
cnt=Counter(); old=0; mx=0
for seed in range(300):
    rng=np.random.default_rng(seed+77)
    k=int(rng.integers(3,9)); starts=rng.choice([0,1,2,3.],k)
    d_=rng.exponential(3,k)+.1; fail=rng.random(k)<.5; shut=fail&(rng.random(k)<.4)
    xl=np.where(fail,starts,starts+d_); xr=np.where(fail,starts+d_,np.inf); tr=np.where(shut,starts+2*d_,np.inf)
    g=dict(xl=xl,xr=xr,tl=starts,tr=tr,n=rng.integers(1,20,k))
    try: d=s.SurpyvalData(**g)
    except ValueError: continue
    cu=P.solvable(s.Gompertz,d); lim=P._the_limit(s.Gompertz,d) if cu else None
    if lim is None: cnt['none']+=1; continue
    R=_at_entry(P._rows(s.Gompertz,d)).log_likelihood
    si=P._Sides(cu)
    a=P._from_below(si.down,1e6)
    v=C.follow(cu,-np.array([4,20,300.,1e3])).value
    for B,x in zip((4,20,300,1e3),v):
        if x>P._from_below(si.down,B)+1e-9*(1+abs(x)): print(seed,'FALLING ABOVE',B,x,P._from_below(si.down,B))
    if np.isfinite(R):
        if abs(a-R)>1e-6: print(seed,'NOT TIGHT',R,a)
    elif a>-1e4: print(seed,'NOT GONE',a)
    if abs(K._falling(si.down,1e6)-a)>1e-3: old+=1
    t=time.time(); f=P.solve(s.Gompertz,d); mx=max(mx,time.time()-t)
    b=np.sinh(np.linspace(-9,9,3001)); top=C.follow(cu,b).value.max(); H=f.best[0].log_likelihood if f.exists else f.limit
    if not f.ended: print(seed,f.why)
    if top>H+f.gap+1e-9*(1+abs(H)): print(seed,'GRID ABOVE',top,H,f.gap)
    r=[]
    for kw in ({},{'solve':True}):
        try: m=s.Gompertz.fit(**g,**kw); r.append((m.maximum,m._neg_ll))
        except Exception as e: r.append(type(e).__name__+str(e)[:300])
    kind='R' if np.isfinite(R) else '-'
    cnt[kind,f.exists,r[0] if isinstance(r[0],str) and 0 else (r[0][0] if not isinstance(r[0],str) else 'refused'),r[1][0] if not isinstance(r[1],str) else 'refused']+=1
    if isinstance(r[0],str)!=isinstance(r[1],str) or isinstance(r[0],str) and r[0]!=r[1]: print(seed,r)
    elif not isinstance(r[0],str) and r[1][1]>r[0][1]+1e-6: print(seed,'WORSE',r)
for k,v in cnt.items(): print(k,v)
print('old one apart',old,'slowest',mx)
