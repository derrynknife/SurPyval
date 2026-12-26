import numpy as np,surpyval as sp
def cases():
    for s in range(1,9000):
        r=np.random.default_rng([3939,s]); f=str(r.choice(['ExpoWeibull','GeneralizedGamma'])); K=str(r.choice(['PH','AFT'])); n=int(r.choice([4,5,6,10,20],p=[.25,.2,.25,.2,.1])); ages=r.choice([4.,6.,9.],n) if r.random()<.6 else np.round(10*r.weibull(1.5,n),1)+.1
        c=r.choice([-1,0,1],n) if r.random()<.5 else (r.random(n)<.4)*1; Z=r.integers(0,2,(n,1)).astype(float)
        fx={'ExpoWeibull':dict(beta=1.5,mu=1.2),'GeneralizedGamma':dict(sigma=.8,Q=.5)}[f]; k=int(r.integers(4)); fixed=[fx,dict(list(fx.items())[:1]),dict(list(fx.items())[1:]),None][k]; kw=dict(n=r.integers(1,4,n)) if r.random()<.4 else {}
        yield '%d %s %s n=%d fixed=%s'%(s,K,f,n,fixed and list(fixed)),(lambda K=K,f=f,ages=ages,c=c,Z=Z,fixed=fixed,kw=kw:getattr(sp,K)(getattr(sp,f)).fit(ages,Z=Z,c=c,fixed=fixed,**kw)),[lambda m:m.sf(5.,[[1.]])]
