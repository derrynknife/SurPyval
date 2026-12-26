import numpy as np,surpyval as sp,surpyval.multivariate as mv,warnings
warnings.simplefilter('ignore')
# how near the line each family leaves "no finite maximum"
rng=np.random.default_rng(8); x=np.exp(rng.normal(0,.6,40)); e=rng.normal(size=40)
for F in (mv.Clayton,mv.Gumbel,mv.Frank,mv.Joe,mv.Gaussian,mv.StudentT):
    r=[]
    for h in (0,1e-15,1e-13,1e-11,1e-9,1e-8,1e-7,1e-6,1e-4,1e-3,1e-2):
        m=F.fit(np.column_stack([x,2*x*(1+h*e)]),margins=[sp.LogNormal]*2); r.append((h,m.maximum,getattr(m,'maximum_exists','-')))
    print(F.name,r)
for mk in (sp.Exponential,sp.Rayleigh,sp.Gamma,sp.ExpoWeibull,sp.GeneralizedGamma):
    c=np.zeros((40,2),int); c[::5]=1
    for cc in (0*c,c):
        try: m=mv.Gumbel.fit(np.column_stack([x,2*x]),c=cc,margins=[mk]*2); print(mk.name,'x2 = 2 x1','censored' if cc.any() else '',m.maximum,getattr(m,'maximum_exists','-'),m.params)
        except Exception as q: print(mk.name,'x2 = 2 x1',type(q).__name__)
