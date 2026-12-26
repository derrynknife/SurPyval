import numpy as np,surpyval as sp,os
F=['NegativeBinomial','BetaGeometric','Hypoexponential','PromotionTime','DiscreteWeibull','Geometric','Poisson','Discretize','Binomial','Bernoulli']
Hs=[a for a in dir(sp) if 'ypoexp' in a.lower() or 'romotion' in a or 'iscretize' in a]
def cases():
    for s in range(1,20000):
        rng=np.random.default_rng([4244,s]); fam=str(rng.choice(['NegativeBinomial','BetaGeometric','Hypoexponential','PromotionTime','DiscreteWeibull','Geometric','Poisson','Discretize','Weibull'],p=[.25,.25,.15,.1,.05,.05,.05,.07,.03]))
        n=int(rng.choice([3,6,12,30,80,200],p=[.1,.2,.25,.25,.15,.05])); disc=fam not in('Hypoexponential','PromotionTime','Weibull')
        src=str(rng.choice(['nb','geo','bg','pois','weib']))
        x=dict(nb=lambda:rng.negative_binomial(2,.3,n),geo=lambda:rng.geometric(.25,n),bg=lambda:rng.geometric(np.clip(rng.beta(1.5,3,n),1e-3,1)),pois=lambda:rng.poisson(5,n),weib=lambda:np.ceil(8*rng.weibull(rng.choice([.8,2.]),n)))[src]().astype(float)
        x=np.minimum(x,300.); x=np.maximum(x,0 if fam=='Poisson' else 1)
        tag=fam; st=0
        if fam=='Hypoexponential': k=int(rng.choice([2,3],p=[.7,.3])); D=sp.Hypoexponential; st=k; tag+=str(k); x=x+rng.uniform(0,1,n).round(2)
        elif fam=='PromotionTime': b=str(rng.choice(['Weibull','LogNormal','Gamma','LogLogistic'])); D=sp.PromotionTime(getattr(sp,b)); tag+=b; x=x+rng.uniform(0,1,n).round(2)
        elif fam=='Discretize': b=str(rng.choice(['Weibull','LogNormal','Gamma'])); D=sp.Discretize(getattr(sp,b)); tag+=b
        else: D=getattr(sp,fam)
        k=str(rng.choice(['exact','right','right','left','interval','mixed','late','window','counts','weights','lfp','zi','fixed'])); low=-1. if fam=='Poisson' else 0.
        e=np.full(n,np.quantile(x,rng.uniform(.4,.95))) if rng.random()<.5 else rng.uniform(np.median(x),1.1*x.max()+1,n); e=np.ceil(e); r=(x>e)*1; kw=dict(x=x)
        if fam=='PromotionTime' or k in('right','lfp','late') or k in('counts','weights') and rng.random()<.5: kw=dict(x=np.where(r==1,e,x),c=r)
        if k=='left': l=rng.random(n)<.3; kw=dict(x=np.where(l,x+1,x),c=np.where(l,-1,0))
        if k in('interval','mixed'):
            w=float(rng.choice([2.,4.])); a=np.floor((x-low-1e-9)/w)*w+low; b=a+w; i=rng.random(n)<(1 if k=='interval' else .5); y=np.where(r==1,e,x); kw=dict(x=np.column_stack([np.where(i,a,y),np.where(i,b,y)]),c=np.where(i,2,r))
        if k=='late': kw['tl']=np.where(rng.random(n)<.6,np.maximum(np.floor(kw['x']*rng.uniform(0,.9,n))-1,low),low)
        if k=='window': kw['tr']=np.where(rng.random(n)<.7,x+np.ceil(rng.uniform(0,6,n)),np.inf)
        if k=='counts': kw['n']=rng.integers(1,6,n)
        if k=='weights': kw['w']=rng.uniform(.2,3,n)
        if k=='lfp': kw['lfp']=True
        if k=='zi': kw['x']=np.where(rng.random(n)<.2,0.,x); kw['zi']=True
        if k=='fixed' and not st:
            nm=list(getattr(D,'parameter_names',['a'])); kw['fixed']={nm[int(rng.integers(len(nm)))]:float(rng.choice([.5,.3,2.]))}
        if st: kw['stages']=st; kw.pop('fixed',None)
        p=np.quantile(x,[.2,.5,.8]); p=np.floor(p) if disc else p
        yield '%d %s %s %s n=%d'%(s,tag,k,src,n),(lambda D=D,kw=kw:D.fit(**kw)),[lambda m,p=p:m.sf(p),lambda m:m.qf([.1,.5,.9]),lambda m,p=p:m.cb(p,on='sf')]
