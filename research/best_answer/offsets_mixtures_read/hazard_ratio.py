"""Hazard ratio: midpoint concavity in the coordinates, all kinds of rows, and own likelihood."""
import numpy as np, surpyval as sp, warnings, sys
from scipy import stats
from surpyval.univariate.parametric.fitters.hazard_ratio_proof import coordinates_with_ratio
from surpyval.univariate.parametric.fitters.concave import in_the_set
warnings.simplefilter('ignore'); np.seterr(all='ignore'); rng=np.random.default_rng(401)
F=['Weibull','Gumbel','Gompertz','DiscreteWeibull','Exponential','Rayleigh','Geometric','Normal','LogNormal','Logistic','LogLogistic','GumbelLEV','BirnbaumSaunders','InverseGaussian']
law={'Normal':stats.norm,'Logistic':stats.logistic,'GumbelLEV':stats.gumbel_r,'Gumbel':stats.gumbel_l,'LogNormal':lambda a,b:stats.lognorm(b,scale=np.exp(a)),'LogLogistic':lambda a,b:stats.fisk(b,scale=a),'Weibull':lambda a,b:stats.weibull_min(b,scale=a),'BirnbaumSaunders':lambda a,b:stats.fatiguelife(a,scale=b),'InverseGaussian':lambda m,l:stats.invgauss(m/l,scale=l),'Exponential':lambda r:stats.expon(scale=1/r),'Rayleigh':lambda s:stats.rayleigh(scale=s)}
import collections; bad=collections.Counter(); ok=collections.Counter(); llbad=collections.Counter()
for it in range(int(sys.argv[1])):
    f=F[it%len(F)]; d=getattr(sp,f); h=float(rng.choice([1e-3,.1,.5,.9,1.5,4,50,1e4]))
    m=int(rng.integers(1,7)); x=np.round(rng.weibull(1.5,m)*6+1); lo,hi=x.copy(),x.copy(); u=rng.random(m)
    hi[u>.6]=np.inf; lo[(u>.35)&(u<.5)]=-np.inf; hi[(u>.5)&(u<=.6)]+=3
    kw={}
    if rng.random()<.5: kw['tl']=np.where(np.isfinite(lo),np.minimum(np.floor(x*rng.random(m)),x-1),-np.inf)
    if rng.random()<.25: kw['tr']=np.where(np.isfinite(hi),hi+2,np.inf)
    try: data=sp.SurpyvalData(xl=lo,xr=hi,**kw)
    except Exception: continue
    k=coordinates_with_ratio(d,data,{},h)
    if k is None: continue
    ok[f]+=1
    v=lambda t:-float(d._neg_ll_func(data,*k.back(t),0.,0.,1.,hr=h))
    dim=d.k
    for _ in range(60):
        c=rng.normal(size=dim)*2; c[-1]=np.exp(rng.normal()-1) if dim==2 or f!='Poisson' else c[-1]
        if f=='BirnbaumSaunders' or f=='InverseGaussian': c=np.exp(rng.normal(size=2)*1.2)
        if f=='Gompertz': c[1]=rng.normal()*.5
        e=c+rng.normal(size=dim)*10.**rng.uniform(-1,.5)
        if not(in_the_set(k.positive,c) and in_the_set(k.positive,e)): continue
        a,b,mid=v(c),v(e),v((c+e)/2)
        if np.isfinite(a+b) and not mid>=(a+b)/2-1e-8*max(1,abs(a),abs(b)): bad[f,h]+=1; ex=(f,h,lo,hi,kw,c,e,a,b,mid)
    if f in law and not kw:
        p=[float(q) for q in k.back(np.abs(c) if f!='Normal' else c)]; L=law[f](*p); E=lo==hi
        r=np.where(E,np.log(h)+L.logpdf(lo)+(h-1)*L.logsf(lo),np.where(np.isinf(hi),h*L.logsf(lo),0))
        i=~E&np.isfinite(hi); A=h*L.logsf(np.where(np.isfinite(lo),lo,-1e9)); B=h*L.logsf(hi); r=np.where(i,A+np.log(-np.expm1(B-A)),r)
        own=r.sum(); pk=-float(d._neg_ll_func(data,*p,0.,0.,1.,hr=h))
        if np.isfinite(own) and abs(own-pk)>1e-6*max(1,abs(own)): llbad[f]+=1; lb=(f,h,p,own,pk,lo,hi)
print(dict(ok)); print('concavity',dict(bad)); print('likelihood',dict(llbad)); 
if bad: print(ex)
if llbad: print(lb)
d=sp.SurpyvalData([5.,6,9,12],w=[1,2,3,4]); print(sp.Gamma.fit([5.,6,9,12],w=[1,2,3,4])._neg_ll, sp.Gamma._neg_ll_func(d,*sp.Gamma.fit([5.,6,9,12],w=[1,2,3,4]).params,0.,0.,1.))
