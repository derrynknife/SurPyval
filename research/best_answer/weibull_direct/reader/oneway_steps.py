"""How many sums shapes_of takes with very many running units. Seed 24073, fixed first."""
import numpy as np
from surpyval.univariate.parametric.fitters import one_way as W
r=np.random.default_rng(24073)
for ratio in(1e1,1e2,1e3,1e4,1e5,1e6,1e7,8e7):
    ev=[];no=0
    for t in range(3000):
        k=int(r.integers(2,6));m=int(r.integers(1,5));y=r.normal(0,np.exp(r.normal(0,1)),k);z=y.mean()-np.exp(r.uniform(-4,4,m))*np.exp(r.normal())
        s=r.random(m);Y=np.r_[y,z];s=W.shapes_of(Y,np.arange(k+m)<k,np.r_[np.ones(k),s/s.sum()*ratio*k])
        if np.isfinite(s.shape[0]):ev.append(s.evaluations[0])
        else:no+=1
    print(f'{ratio:.0e} running to a failure: median {np.median(ev)}, 99% {np.quantile(ev,.99):.0f}, most {max(ev):.0f}, not solved {no}',flush=True)
