import numpy as np,surpyval as sp,surpyval.multivariate as mv
F=dict(Clayton=mv.Clayton,Frank=mv.Frank,Gumbel=mv.Gumbel,Joe=mv.Joe,AMH=mv.AMH,Gaussian=mv.Gaussian,StudentT=mv.StudentT)
def cases():
    s=0
    while True:
        s+=1; rng=np.random.default_rng([5150,s]); fam=list(F)[s%7]; D=int(rng.choice([2,2,2,3,4])); 
        if fam=="AMH" or (fam=="StudentT" and s%3): D=2
        N=int(rng.choice([4,8,20,60,150] if fam!="StudentT" else [4,8,20])); rho=rng.choice([0,.3,.7,.95,.999,1.,-.5 if D==2 else .5]); z0=rng.normal(size=N); z=np.column_stack([rho*z0+np.sqrt(1-rho**2)*rng.normal(size=N) for _ in range(D)]) if rho<1 else np.column_stack([z0]*D)
        kind=['exact','right','left','interval','mixed','ties','trunc'][int(rng.integers(7))]; mk=[sp.Weibull,sp.LogNormal,sp.Exponential,sp.Gamma,sp.Normal][int(rng.integers(5))]
        x=np.exp(.5*z+rng.normal(0,.3,D)) if rng.random()<.7 or rho<1 else np.exp(z)*np.array([1,2,.5,3])[:D]
        if kind=='ties': x=np.ceil(x*4)/4
        kw={}; c=np.zeros((N,D),int)
        if kind in('right','mixed'): u=np.quantile(x,.7); c[x>u]=1; x=np.minimum(x,u) if kind=='right' else x
        if kind in('left','mixed'): l=np.quantile(x,.25); c[x<l]=-1; x=np.maximum(x,l)
        xl=xr=None
        if kind in('interval',): 
            iv=rng.random((N,D))<.4; g=.5; c[iv]=2; xl=np.where(iv,np.floor(x/g)*g+1e-3,x); xr=np.where(iv,np.floor(x/g)*g+g,x); kw=dict(xl=xl,xr=xr,c=c)
        else: kw=dict(x=x,c=c)
        if kind=='trunc': t=np.stack([np.where(rng.random((N,D))<.4,x*rng.uniform(.2,.9,(N,D)),-np.inf),np.full((N,D),np.inf)],-1); kw['t']=t
        if rng.random()<.3: kw['n']=rng.integers(1,5,N)
        if mk is not None: kw['margins']=[mk]*D if rng.random()<.8 else [mk,sp.LogNormal,mk,mk][:D]
        kw['how']='IFM' if rng.random()<.8 or D>2 else 'MLE'
        if D==2 and fam in('Clayton','Gumbel','Joe') and rng.random()<.3: kw['rotation']=int(rng.choice([90,180,270]))
        if D>2 and fam in('Gaussian','StudentT') and rng.random()<.4: kw['structure']='exchangeable'
        nm='%d %s D=%d N=%d rho=%g %s %s %s %s'%(s,fam,D,N,rho,kind,getattr(mk,'name',mk),kw['how'],{k:kw[k] for k in('rotation','structure') if k in kw})
        yield nm,(lambda fam=fam,kw=kw:F[fam].fit(**kw))
        if s%9==0 and D==3 and N<30: yield nm+' vine',(lambda kw={k:v for k,v in kw.items() if k not in('structure','rotation')}:mv.Vine.fit(**kw))
        if s%6==0 and D==2: Z=rng.normal(size=(N,1)); yield nm+' regression',(lambda fam=fam,kw={k:v for k,v in kw.items() if k in('x','c','xl','xr','n','how')},Z=Z,mk=mk:mv.CopulaRegression.fit(Z=[Z,Z],copula=F[fam],margins=[mk or sp.Weibull]*2,**kw))
