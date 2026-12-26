"""What the fits with late entry say, by my own likelihood: peaks, existence, better fits."""
import sys,time,json,warnings,collections,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
from mine import *
from surpyval.univariate.regression.additive_hazards import _shape_ceiling as C
seed,a,b_=map(int,sys.argv[1:4]); only=set(map(tuple,json.load(open(sys.argv[-1])))) if sys.argv[-1].endswith("json") else None; T=collections.Counter(); slow=[]
FIT={"W":sp.WeibullAH,"G":sp.AH(sp.Gompertz)}
for i in range(a,b_):
  for kd in KINDS:
    x,e,c,n,Z=data(seed,i,kd); last=x.max()
    for k in "WG":
        if only is not None and (k,kd,i) not in only: continue
        try: m=FIT[k].fit(x,Z=Z,c=c,tl=np.where(e>0,e,-np.inf),**({"w":n} if kd=="weights" else {}))
        except Exception: continue
        D=(x,e,c,n,Z); p=np.asarray(m.params,float); r=np.random.default_rng([seed,i,3]); L=lambda q:ll(k,q[1],q[0]**-q[1],q[2:],D) if k=="W" else ll(k,q[0],q[1],q[2:],D)
        with np.errstate(all="ignore"): lam=p[0]**-p[1] if k=="W" else p[1]
        own=L(p); s=p[1] if k=="W" else p[0]
        t=time.time(); ex=m.maximum_exists; q=m.maximum_check(); t=time.time()-t; slow.append((t,k,kd,i,q.status))
        near=max(best(k,s+d*(s if k=="W" else max(abs(s),1/last)),D,2,r)[0] for d in (0,.01,-.01,.03,-.03))
        wide=max(best(k,v if k=="W" else sg*v/last,D,1,r)[0] for v in ((.02,.1,.3,.7,1,1.4,2.5,5,10) if k=="W" else (.1,1,3,8,20)) for sg in ((1,) if k=="W" else (1,-1)))
        star=None
        if k=="W" and np.all(e>0):
            R=C.Rows(x,c==0,n,Z,C.NEXT,e); z=C.best_at(R,0.); star=float(C.log_likelihood(R,0.,z[0],z[1:]).lo) if z is not None else None
        f=[]
        if near>own+1e-5: f.append(f"near higher {near-own:.2g}")
        if q.status=="proven" and max(near,wide)>own+1e-5: f.append("PROVEN BUT BEATEN")
        if ex is True and star is not None and star>max(own,near,wide)+1e-6: f.append("EXISTS BUT l* ABOVE")
        if q.status=="beaten":
            v=L(np.asarray(q.params,float)); f+= [] if abs(v-own-q.by*(1))<1e-4*(1+abs(q.by)) else [f"BY {q.by} mine {v-own}"]
        if star is not None and star>max(own,wide)+1e-5 and m.maximum in("not proven","verified"): f.append(f"l* above by {star-own:.2g}")
        if q.status not in("proven","beaten") and wide>own+1e-4: f.append(f"wide higher {wide-own:.3g}")
        T[k,m.maximum,q.status,ex,"; ".join(w.split(" by ")[0].split(" higher ")[0] for w in f)]+=1
        if f or only is not None: print(k,kd,i,m.maximum,"|",q.status,ex,"|",round(own,5),np.round(p,4),f,"" if q.status=="proven" else str(getattr(q,"why",""))[:80],flush=True)
print("===="); [print(v,k_) for k_,v in T.most_common()]; print("slowest",sorted(slow)[-4:],"mean",np.mean([s[0] for s in slow]))
