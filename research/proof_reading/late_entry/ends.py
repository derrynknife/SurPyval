"""Each bound by itself against members of its region: the far ends, next to 0, and one range of shapes with multipliers."""
import sys,collections,numpy as np
from mine import *
from surpyval.univariate.regression.additive_hazards import _shape_ceiling as C
seed,N=int(sys.argv[1]),int(sys.argv[2]); T=collections.Counter(); least=collections.defaultdict(lambda:np.inf); bad=[]
def against(name,top,kind,shapes,D,r,tag):
    if not np.isfinite(top): T[name,"none"]+=1; return
    T[name,"bound"]+=1; hi=-np.inf
    for s in shapes:
        for j in range(12):
            lam,b=point(kind,D,r,s,j%2==0); hi=max(hi,ll(kind,s,lam,b,D))
        hi=max(hi,best(kind,s,D,1,r)[0])
    least[name]=min(least[name],top-hi)
    if hi>top+1e-9: bad.append((name,tag,top,hi))
for i in range(N):
  for kd in KINDS:
    D=x,e,c,n,Z=data(seed,i,kd); r=np.random.default_rng([seed,i,KINDS.index(kd),5]); last=x.max()
    rows=C.Rows(x,c==0,n,Z,C.WEIBULL,e if np.any(e>0) else None)
    if rows.e is None: continue
    by=C.late_balances(rows); early=C.early_balances(rows); first=C.early_balances(rows,last=False)
    for one in by[:2]:
        if early:
            for S in (1.,2.,5.,12.):
                against("far_up",C.far_up(rows,S,one,early),"W",S*np.r_[1,1+r.exponential(.3,3)],D,r,(kd,i,S))
            for S in (.5,2.,6.,15.):
                R=rows._replace(law=C.RISING); against("gompertz_up",C.gompertz_up(R,S,one,early),"G",S/last*np.r_[1,1+r.exponential(.3,3)],D,r,(kd,i,S))
    for one in [*by[:2],*first[:3]]:
        for S in (1.,3.,8.,20.):
            R=rows._replace(law=C.FALLING); against("late_down",C.late_down(R,S,one,first),"G",-S/last*np.r_[1,1+r.exponential(.3,3)],D,r,(kd,i,S))
    if np.any(e==0):
        for sm in (.4,.1,.02):
            p=C.best_at(rows,sm)
            if p is not None: against("next_to_0",C.next_to_0(rows,sm/2,C._multipliers(rows,p,sm)),"W",sm/2*np.r_[1,r.random(3)],D,r,(kd,i,sm))
    for law,kind,sg in ((C.WEIBULL,"W",1),(C.NEXT,"W",1),(C.RISING,"G",1),(C.FALLING,"G",-1)):
        if law is C.NEXT and not np.all(e>0): continue
        R=rows._replace(law=law)
        for a in ([0,.3,.9] if law is C.NEXT else [.3,1.,2.5,7.] if kind=="W" else [0,.5,3.,9.]):
            wd=r.choice([.002,.01,.04]); b=min(a+wd*max(a,1),1.) if law is C.NEXT else a+wd*max(a,1); m=.5*(a+b); fl=float(r.choice([0.,1e-8]))
            p=C.best_at(R,m,fl)
            if p is None: T["range none",law.__class__.__name__]+=1; continue
            q=C._multipliers(R,p,m,fl); k=np.exp(r.normal(0,.01,x.size)) if r.random()<.3 else 1.
            top=C.over_ranges(R,np.array([a]),np.array([b]),C._Set((q[0]*k)[None],q[1][None],np.array([fl])))[0]
            sh=np.array([a if a>0 else 1e-9,m,b]); against("range "+("Next" if law is C.NEXT else "W" if kind=="W" else "G+" if sg>0 else "G-"),top,kind,sh if kind=="W" else sg*sh/last,D,r,(kd,i,a,b,fl))
print(dict(T)); print({k:float(v) for k,v in least.items()}); print("ABOVE:",len(bad)); [print(b) for b in bad[:20]]
