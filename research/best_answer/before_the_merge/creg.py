import numpy as np,surpyval as sp,surpyval.multivariate as mv
F=dict(Clayton=mv.Clayton,Frank=mv.Frank,Gumbel=mv.Gumbel,Joe=mv.Joe,AMH=mv.AMH,Gaussian=mv.Gaussian)
def cases():
    for s in range(1,5000):
        rng=np.random.default_rng([2718,s]); fam=list(F)[s%6]; N=int(rng.choice([12,30,80])); rho=rng.choice([0,.5,.9,1.]); z=rng.normal(size=N); Z=rng.normal(size=(N,1)); e=np.column_stack([z,rho*z+np.sqrt(1-rho**2)*rng.normal(size=N)]); x=np.exp(.4*e+.3*Z); c=np.zeros((N,2),int); u=np.quantile(x,rng.choice([.6,1.])); c[x>u]=1; x=np.minimum(x,u); how=str(rng.choice(['MLE','IFM','IFM'])); mk=[sp.WeibullPH,sp.LogNormalAFT][int(rng.integers(2))]
        kw=dict(x=x,c=c,Z=[Z,Z],copula=F[fam],margins=[mk]*2,how=how)
        if rng.random()<.25: kw['Z_dependence']=Z
        yield '%d %s N=%d rho=%g %s %s %s'%(s,fam,N,rho,how,getattr(mk,'name','LogNormalAFT'),'dep' if 'Z_dependence' in kw else ''),(lambda kw=kw:mv.CopulaRegression.fit(**kw))
