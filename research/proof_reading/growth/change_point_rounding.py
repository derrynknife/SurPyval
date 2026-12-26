import numpy as np, warnings, time; warnings.simplefilter("ignore")
from surpyval.recurrent import ChangePoint, GoelOkumoto, CoxLewis
from surpyval.recurrent.parametric import _change_point_proof as c
import mpmath as mp; mp.mp.dps=60
def ex(at,k,v):
    n1,n2=int(at.n1[k]),int(at.n2[k]); a1,a2=mp.mpf(float(at.a1[k])),mp.mpf(float(at.a2[k])); v=mp.mpf(float(v)); d=v*(a1-a2); n=n1+n2
    r=mp.sqrt((n+d)**2-4*d*n1); p=2*n1/(n+d+r); q=2*n2/(n-d+r)
    return float(n1*mp.log(p)+n2*mp.log(q)-v*(p*a1+q*a2)+mp.mpf(float(at.fixed[k])))
rng=np.random.default_rng(20261228); rows=[]
for lu in range(-3,-14,-1):
    w=lo=0.
    for _ in range(150):
        n1,n2=rng.integers(1,30,2); x=np.r_[np.sort(rng.uniform(.1,5,n1)),5+5*10.**lu*rng.uniform(.2,2,n2)]
        at=c.times_of(x,0.,10.,np.array([[5.,5.]]),False); V=(n1+n2)/np.minimum(at.a1,at.a2); f=10.**rng.uniform(-4,0)
        h=c._convex(at,V*f)[0][0]; e=ex(at,0,V[0]*f); w=max(w,h-e); lo=min(lo,h-e)
    print("late within 1e%d: h too high by %.2g, too low by %.2g"%(lu,w,-lo))
t0=time.time(); k=0; cases={}
for lu in (-6,-8,-9,-10,-11):
  for s in range(6):
    r=np.random.default_rng(1000*(-lu)+s); n1,n2=8,20
    x=np.r_[np.sort(r.uniform(.1,5,n1)),5+5*10.**lu*np.sort(r.uniform(.2,2,n2)),10.]; cc=np.r_[np.zeros(n1+n2),1]
    try: m=ChangePoint(GoelOkumoto,tau=5.).fit(x,c=cc); a=(m.maximum,m.maximum_gap)
    except Exception as e: a=(type(e).__name__,None)
    cases.setdefault((lu,a[0]),[]).append(a[1])
    if time.time()-t0>45: break
print(cases)
