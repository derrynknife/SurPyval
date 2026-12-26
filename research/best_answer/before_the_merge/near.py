import numpy as np,surpyval as sp,surpyval.multivariate as mv
F=dict(Clayton=mv.Clayton,Frank=mv.Frank,Gumbel=mv.Gumbel,Joe=mv.Joe,Gaussian=mv.Gaussian,StudentT=mv.StudentT)
M=dict(Weibull=sp.Weibull,LogNormal=sp.LogNormal,Exponential=sp.Exponential,Gamma=sp.Gamma,Rayleigh=sp.Rayleigh,Normal=sp.Normal,Logistic=sp.Logistic,LogLogistic=sp.LogLogistic)
def cases():
    s=0
    while True:
        s+=1; rng=np.random.default_rng([616,s]); fam=list(F)[s%6]; mk=list(M)[int(rng.integers(8))]; N=int(rng.choice([4,8,20,60])); x=np.exp(rng.normal(0,.6,N)) if rng.random()<.7 else np.round(rng.uniform(1,40,N),1)
        how_=['scaled','power','same','one row off a little','one row off','noise 1e-12','noise 1e-6','noise 1e-3','reversed','rounded to 3 digits','two rows in another order'][int(rng.integers(11))]
        y=x*rng.choice([.5,2,3.7,10])
        if how_=='power': y=2*x**rng.choice([.5,1.7])
        if how_=='same': y=x.copy()
        if how_=='one row off a little': y[0]*=1+10.**rng.uniform(-13,-4)
        if how_=='one row off': y[0]*=1.3
        if how_.startswith('noise'): y=y*(1+float(how_[6:])*rng.normal(size=N))
        if how_=='reversed': y=3/x if mk not in('Normal','Logistic') else 50-x
        if how_=='rounded to 3 digits': y=np.array([float('%.3g'%v) for v in y])
        if how_=='two rows in another order': o=np.argsort(x); y[o[[0,1]]]=y[o[[1,0]]]
        X=np.column_stack([x,y]); c=np.zeros((N,2),int); cen=rng.random()<.3
        if cen: k=rng.random(N)<.3; c[k]=1
        kw=dict(x=X,c=c,margins=[M[mk]]*2,how='IFM')
        if fam in('Clayton','Gumbel','Joe') and how_=='reversed': kw['rotation']=90
        if rng.random()<.2: kw['n']=rng.integers(1,4,N)
        yield '%d %s %s N=%d %s%s'%(s,fam,mk,N,how_,' censored' if cen else ''),(lambda fam=fam,kw=kw:F[fam].fit(**kw))
