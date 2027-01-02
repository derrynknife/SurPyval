import surpyval as s,numpy as np,time,warnings,sys; warnings.simplefilter('ignore')
from surpyval.univariate.parametric.fitters.offset_profile import highest_peak
rng=np.random.default_rng(int(sys.argv[1])); t0=time.time(); from collections import Counter; st=Counter()
while time.time()-t0<40:
    n=int(rng.integers(3,10)); 
    x=np.round(np.concatenate([rng.normal(0,1,n)*rng.choice([.1,1]),rng.normal(rng.choice([3,10,30]),rng.choice([.1,1,5]),n)]),2)
    c=np.where(rng.random(2*n)<rng.choice([0,.3]),1,0)
    if (c==0).sum()<3 or np.ptp(x[c==0])==0: continue
    for d in (s.Weibull,s.LogNormal,s.LogLogistic):
        v=highest_peak(d,s.SurpyvalData(x,c=c)); st[d.name,None if v is None else (v.peaks,v.above_the_limit)]+=1
        if v and v.peaks>1: print(d.name,v,x.tolist(),c.tolist())
for a in sorted(st,key=str): print(a,st[a])
