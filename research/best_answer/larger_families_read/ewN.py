# the lines through two neighbouring shapes, with and without the N, against the profile itself
import numpy as np,surpyval as sp
from surpyval.univariate.parametric import _expo_weibull_maximum as E
from surpyval.univariate.parametric._maximum_exists import failure_ranges
from surpyval.univariate.parametric._shape_profile import scaled,cells,Shapes
np.seterr(all='ignore'); worst={1:[],'N':[]}
for s in range(60):
    rng=np.random.default_rng([90210,s]); N=int(rng.choice([10,40,200])); x=np.exp(rng.normal(0,1,N)*rng.choice([.3,1])); D=scaled(*failure_ranges(sp.ExpoWeibull,sp.SurpyvalData(x))); n=D.rows.units
    lam=np.arange(-3,.81,.05); S=E._path(D.rows,lam,(0.,1.,0.),3e-4); i=np.arange(0,len(lam),19); 
    for w in (3,6,9):
        k=np.arange(0,len(lam),w); T=Shapes(*(v[k] for v in S))
        for name,f in ((1,E._known_low),('N',lambda m:n*E._known_low(m))):
            up=cells(T,np.exp(T.shape),f)
            for j in range(1,len(k)): 
                if np.isfinite(up[j]): worst[name].append((np.max(S.low[k[j-1]:k[j]+1])-up[j],s,N))
for q in worst: v=sorted(worst[q],reverse=True); print('known times',q,'cells',len(v),'members above the ceiling',sum(a[0]>1e-7 for a in v),'worst',v[0])
