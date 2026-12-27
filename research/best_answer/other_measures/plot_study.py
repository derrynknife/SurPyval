import numpy as np, sys, time, warnings, collections
import surpyval as sp
from surpyval.univariate.nonparametric.plotting_positions import plotting_positions
from surpyval.univariate.parametric.fitters.plot_proof import *
from surpyval.univariate.parametric.fitters.mpp import _offset_cap
rng=np.random.default_rng(int(sys.argv[1])); C=collections.Counter(); tf=tc=0
for it in range(int(sys.argv[2])):
    D=[sp.Weibull,sp.LogNormal,sp.LogLogistic][it%3]
    n=int(rng.choice([4,6,10,30,100]))
    x=[rng.weibull(2,n)*10+20,rng.lognormal(0,.7,n)+5,rng.normal(20,2,n),rng.exponential(4,n)+3][rng.integers(4)]
    c=(rng.random(n)<rng.choice([0,.3])).astype(int)
    if len(np.unique(x[c==0]))<3: continue
    t0=time.perf_counter()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always'); m=D.fit(x,c=c,how='MPP',offset=True)
    t1=time.perf_counter()
    d=m.data; X,r,dd,F=plotting_positions(x=d['x'],c=d['c'],n=d['n'],t=d['t'],heuristic='Nelson-Aalen')
    k=(dd>0)&(F>0)&(F<1); X=X[k];Y=D.mpp_y_transform(F[k])
    t2=time.perf_counter(); v=straightest(D,X,Y,m.gamma,_offset_cap(d['x'],d['c'])); t3=time.perf_counter()
    tf+=t1-t0;tc+=t3-t2
    key=(v.exists,v.short_by is not None, v.better is not None,len(w)); C[key]+=1
    if key not in ((True,True,False,0),(False,False,False,0)): print(D.name,n,m.gamma,v,'%.4f'%(t3-t2), x.tolist() if n<7 else '')
print(C,'fit',tf,'check',tc)
