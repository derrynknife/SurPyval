import numpy as np, time, warnings, sys
import surpyval as sp
from surpyval.univariate.parametric.fitters.spacings_proof import *
from surpyval.univariate.parametric.fitters.offset_spacings import best_offset,_Offsets
rng=np.random.default_rng(int(sys.argv[1]))
t00=time.time()
for it in range(int(sys.argv[2])):
    D=[sp.Weibull,sp.LogNormal,sp.LogLogistic][it%3]
    n=int(rng.choice([4,6,10,30,100]))
    x=[rng.weibull(2,n)*10+20,rng.lognormal(0,.7,n)+5,rng.normal(20,2,n),rng.exponential(4,n)+3][rng.integers(4)]
    c=(rng.random(n)<rng.choice([0,.3])).astype(int)
    if len(np.unique(x[c==0]))<3: continue
    t0=time.perf_counter()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always'); m=D.fit(x,c=c,how='MPS',offset=True)
    t1=time.perf_counter()
    r=spacings_of(m.data['x'],m.data['c'],m.data['n'])
    v=best_offset(D,r,[m.gamma,*m.params]); t2=time.perf_counter()
    b=''
    if v.better is not None:
        f=lambda p:-D.neg_mean_D(m.data['x']-p[0],m.data['c'],m.data['n'],-np.inf,np.inf,*p[1:])*n
        b=(v.better.round(4).tolist(), f(v.better)-f([m.gamma,*m.params]))
    print(D.name,n,int(c.sum()),'fit %.2f check %.2f'%(t1-t0,t2-t1),v.exists,v.short_by,v.reason[:40],b,[str(i.message)[:40] for i in w], np.round([m.gamma,*m.params],4))
print(time.time()-t00)
