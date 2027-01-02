import sys, numpy as np, warnings, collections, surpyval as sp
from surpyval.univariate.parametric.fitters.moments_proof import *
from surpyval.univariate.parametric.fitters.moments_proof import _weibull,_loglogistic,_lognormal
for f,lo,hi in((_weibull,1e-7,50),(_lognormal,1e-7,15),(_loglogistic,1e-7,1/3-1e-9)):
    g=np.array([f(u)[1] for u in np.r_[np.geomspace(lo,hi,4000)]]); print(f.__name__,g[0],g[-1],np.diff(g).min(), [f(u)[1] for u in (.9e-4,1.1e-4)])
C=collections.Counter(); bad=[]
rng=np.random.default_rng(int(sys.argv[1]))
F=[(sp.Weibull,(10,1.5)),(sp.LogNormal,(1,.6)),(sp.LogLogistic,(10,5.)),(sp.Gamma,(2,.2)),(sp.Exponential,(.1,)),(sp.Rayleigh,(3.,)),(sp.BirnbaumSaunders,(1.5,10.)),(sp.Normal,(9,1)),(sp.InverseGaussian,(3,2.)),(sp.Gumbel,(9,1))]
for it in range(60):
    D,p=F[it%10]; off=bool(rng.random()<.6) and D.name in('Weibull','LogNormal','LogLogistic','Gamma','Exponential','Rayleigh')
    n=int(rng.integers(3,40)); x=D.random(n,*p,random_state=rng)
    if rng.random()<.4: x=np.abs(rng.normal(10,2,n))
    if D.name=='BirnbaumSaunders' and rng.random()<.5: x=rng.lognormal(0,3,n)
    e,why=solution_exists(D,x,off)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try: m=D.fit(x,how='MOM',offset=off); said=any('did not match' in str(i.message) for i in w)
        except ValueError as err: said='err'
    C[(off,e,said)]+=1
    if (e is True and said) or (e is False and not said): bad.append((D.name,off,n,e,why,said,m.gamma,m.params, x.min(),m.res.fun if getattr(m,'res',None) else None))
print(C)
for b in bad[:20]: print(b)
