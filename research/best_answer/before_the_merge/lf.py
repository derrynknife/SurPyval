import numpy as np,surpyval as sp,os
def B(p):
    return [lambda m:m.sf(p),lambda m:m.qf([.1,.5,.9])]+([lambda m:m.cb(p,on='sf')] if os.environ.get('CB') else [])
G=['ExpoWeibull','GeneralizedGamma','GeneralizedF','Beta4']
O=['Weibull','Gamma','LogNormal','Exponential','Normal','Gumbel','GumbelLEV','Logistic','LogLogistic','Rayleigh','Uniform','Beta','DiscreteWeibull','Geometric','Poisson','InverseGaussian','Frechet','Gompertz','Lindley','BirnbaumSaunders']
O=[o for o in O if hasattr(sp,o)]
def cases():
    for s in range(1,20000):
        rng=np.random.default_rng([4142,s]); big=rng.random()<.7; fam=str(rng.choice(G,p=[.4,.37,.05,.18]) if big else rng.choice(O)); D=getattr(sp,fam)
        n=int(rng.choice([4,8,15,30,80,300],p=[.1,.2,.25,.25,.15,.05])); src=str(rng.choice(['weibull','gamma','lognormal','bump','mix']))
        x={'weibull':lambda:rng.weibull(rng.choice([.7,1.5,3.]),n),'gamma':lambda:rng.gamma(rng.choice([.6,2.,8.]),size=n),'lognormal':lambda:np.exp(rng.choice([.3,1.])*rng.normal(size=n)),'bump':lambda:rng.beta(2,3,n),'mix':lambda:np.where(rng.random(n)<.4,rng.weibull(.8,n),3+rng.weibull(4,n))}[src]()
        disc=fam in('DiscreteWeibull','Geometric','Poisson')
        if fam=='Beta': x=(x/(1.1*x.max()))
        elif disc: x=np.ceil(4*x)
        else:
            x=x*10
            if fam in('Normal','Gumbel','GumbelLEV','Logistic'): x=x-5
            if rng.random()<.6: x=np.round(x,int(rng.choice([1,3])))+(0. if fam in('Normal','Gumbel','GumbelLEV','Logistic') else .05)
        k=str(rng.choice(['exact','right','right','left','interval','mixed','late','window','counts','weights','lfp','zi','offset','fixed']))
        kw=dict(x=x); e=rng.uniform(np.median(x),1.1*x.max(),n) if rng.random()<.6 else np.full(n,np.quantile(x,rng.uniform(.4,.95)))
        if disc: e=np.ceil(e)
        r=np.where(x>e,1,0)
        if k in('right','lfp','late','counts','weights') and not(k in('counts','weights') and rng.random()<.5): kw=dict(x=np.where(r==1,e,x),c=r)
        if k=='left': l=rng.random(n)<.3; kw=dict(x=np.where(l,x*1.2 if fam!='Beta' else x,x),c=np.where(l,-1,0))
        if k in('interval','mixed') :
            w=(np.ptp(x)+1e-3)/rng.choice([3.,6.,15.]); lo=x.min()-1e-9 if fam in('Normal','Gumbel','GumbelLEV','Logistic') else 0.
            a=lo+np.floor((x-lo)/w)*w; b=a+w
            if fam=='Beta': b=np.minimum(b,1.)
            if disc: a,b=x-1,x+1
            i=rng.random(n)<(1 if k=='interval' else .5); q=np.where(i,2,r)
            y=np.where(r==1,e,x); kw=dict(x=np.column_stack([np.where(i,a,y),np.where(i,b,y)]),c=q)
        if k=='late': kw['tl']=np.where(rng.random(n)<.6,kw['x']-np.abs(kw['x'])*rng.uniform(.05,.9,n),(-np.inf if fam in('Normal','Gumbel','GumbelLEV','Logistic') else 0.)); 
        if k=='late' and disc: kw['tl']=np.floor(np.maximum(kw['tl']-1,0))
        if k=='window': kw['tr']=np.where(rng.random(n)<.6,x+np.abs(x)*rng.uniform(.05,1,n)+.1,np.inf) if fam!='Beta' else np.full(n,1.)
        if k=='counts': kw['n']=rng.integers(1,6,n)
        if k=='weights': kw['w']=rng.uniform(.2,3,n)
        if k=='lfp': kw['lfp']=True
        if k=='zi': kw['x']=np.where(rng.random(n)<.2,0.,x); kw['zi']=True
        if k=='offset': kw['x']=x+20; kw['offset']=True
        if k=='fixed':
            nm=D.parameter_names[int(rng.integers(len(D.parameter_names)))]; kw['fixed']={nm:float(rng.choice([1.,2.,.5]))}
        yield '%d %s %s %s n=%d'%(s,fam,k,src,n),(lambda D=D,kw=kw:D.fit(**kw)),B(np.quantile(x,[.2,.5,.8]))
