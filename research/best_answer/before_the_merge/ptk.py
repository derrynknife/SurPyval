import numpy as np,surpyval as sp
def cases():
    for s in range(1,20000):
        r=np.random.default_rng([8181,s]); f=str(r.choice(['Weibull','LogNormal','Gamma','Rayleigh','InverseGaussian'])); D=sp.PromotionTime(getattr(sp,f)); n=int(r.choice([3,5,10,30,100],p=[.15,.2,.3,.25,.1]))
        x=np.round(10*(r.weibull(r.choice([1.,2.,4.]),n) if r.random()<.6 else r.gamma(3,size=n)/3),2)+.05; e=np.quantile(x,r.uniform(.5,1.)); kw=dict(x=np.minimum(x,e),c=(x>e)*1); k=str(r.choice(['plain','late','counts','weights'],p=[.7,.1,.1,.1]))
        if k=='late': kw['tl']=np.where(r.random(n)<.5,kw['x']*.3,0.)
        if k=='counts': kw['n']=r.integers(1,5,n)
        if k=='weights': kw['w']=r.uniform(.3,3,n)
        q=np.quantile(x,[.2,.5,.8]); yield '%d PT%s %s n=%d'%(s,f,k,n),(lambda D=D,kw=kw:D.fit(**kw)),[lambda m,q=q:m.sf(q),lambda m,q=q:m.cb(q,on='sf')]
