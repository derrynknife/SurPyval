import time,warnings
import numpy as np, surpyval as s
from surpyval.univariate.parametric.fitters import solved_peaks as P, _one_curve as C, _curve_ceiling as K
from surpyval.tests.univariate.parametric.test_solve import by_chance
warnings.simplefilter('ignore')
rng=np.random.default_rng(1); looked=0; below=0; tight=[]
for seed in range(5000,5150):
    try: d=s.SurpyvalData(**by_chance(seed))
    except ValueError: continue
    cu=P.solvable(s.Gompertz,d); lim=P._the_limit(s.Gompertz,d) if cu else None
    if lim is None or lim.log_likelihood==np.inf: continue
    si=P._Sides(cu); pc=P._Pieces(si,lim,P._Work(len(cu.n),np.inf))
    with np.errstate(all='ignore'):
        lo=np.sinh(rng.uniform(-6,6,20)); w=rng.exponential(.1,20)*np.maximum(1,abs(lo)); hi=lo+w
        hi=np.where((lo<0)&(hi>0),0.0,hi)
        lo=np.append(lo,[0,-.2]);hi=np.append(hi,[.2,0])
        top=pc.over(lo,hi,-np.inf); sl=si.slopes(lo,hi)
        looked+=np.isfinite(top).sum()
        vals=[]
        for p in np.linspace(0,1,7):
            b=lo+p*(hi-lo); v=C.follow(cu,b); vals.append(v.value)
            if np.any(v.value>top+1e-9*(1+abs(v.value))): print(seed,'ABOVE',lo,hi)
            h=1e-5*np.maximum(1,abs(b)); 
            # slope at the held best k
            ok=np.isfinite(v.log_k)
            g=(C.likelihood(cu,b+h,np.where(ok,v.log_k,0))-C.likelihood(cu,b-h,np.where(ok,v.log_k,0)))/(2*h)
            bad=ok&np.isfinite(sl.slope.lo)&((g<sl.slope.lo-1e-4*(1+abs(g)))|(g>sl.slope.hi+1e-4*(1+abs(g))))&(abs(b)<100)&(b!=0)
            if bad.any(): print(seed,'SLOPE',b[bad],g[bad],sl.slope.lo[bad],sl.slope.hi[bad])
        for B in (4.,16.,64.,512.,1e4):
            e=P._from_below(si.down,B)
            v=C.follow(cu,-B*np.geomspace(1,50,25)).value
            if np.isfinite(e): below+=1
            if np.any(v>e+1e-9*(1+abs(v))): print(seed,'FALLING ABOVE',B,e,v.max())
        from surpyval.univariate.parametric.fitters.windowed_gompertz import _at_entry
        R=_at_entry(P._rows(s.Gompertz,d)).log_likelihood; tight.append((R,P._from_below(si.down,1e7),K._falling(si.down,1e7)))
print(looked,below); 
for R,a,o in tight:
    if np.isfinite(R) or a>-1e3: print(R,a,o)
print(sum(1 for R,a,o in tight if o>-1e3 and R==-np.inf))
