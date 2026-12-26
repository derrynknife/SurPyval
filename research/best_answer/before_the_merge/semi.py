import numpy as np,surpyval as sp,warnings
from surpyval.datasets import *  # noqa
import surpyval.datasets as DS
B=[lambda m:m.standard_errors() if callable(getattr(m,'standard_errors',None)) else getattr(m,'se',[0.])]
def docs():
    for nm in ('lung','rossi','heart','kidney','framingham','pbc2','mgus2'):
        f=getattr(DS,'load_'+nm,None) or getattr(DS,nm,None)
        if f is None: continue
        try: df=f() if callable(f) else f
        except Exception: continue
        yield nm,df
def cases():
    for s in range(1,5000):
        rng=np.random.default_rng([909,s]); N=int(rng.choice([6,15,40,150,600],p=[.2,.3,.3,.15,.05])); p=int(rng.choice([1,2,3])); Z=rng.normal(size=(N,p)) if rng.random()<.6 else rng.integers(0,2,(N,p)).astype(float); b=rng.normal(0,.7,p); x=np.ceil(10*(rng.exponential(size=N)*np.exp(-Z@b))**(1/1.5))/rng.choice([1.,2.])
        k=['right exact','interval','interval late','efron late','breslow','PO','PO late','strata','weights','left','drop','dup covariate','grouped'][int(rng.integers(13))]; end=rng.uniform(4,25,N); c=np.where(x>end,1,0); x1=np.minimum(x,np.ceil(end)); kw={}
        late=np.where(rng.random(N)<.5,np.floor(x1*rng.uniform(0,.9,N)),0.)
        if k in('interval','interval late','grouped','left','drop'):
            w=rng.choice([1.,3.,6.]); xl=np.floor(x/w)*w; xr=xl+w; iv=rng.random(N)<(1. if k=='grouped' else .6); c=np.where(iv,2,c); xl=np.where(iv,xl,x1); xr=np.where(iv,xr,x1)
            if k=='left': j=rng.random(N)<.3; c=np.where(j,-1,c); xl=np.where(j,x1,xl); xr=np.where(j,x1,xr)
            kw=dict(x=np.column_stack([xl,xr]),c=c)
            if k=='interval late': kw['tl']=np.where(rng.random(N)<.5,np.floor(np.maximum(xl-1e-9,0)*rng.uniform(0,.95,N)),0.)
            if k=='drop': Z[:,0]=(c!=0)*1.
            f=lambda kw=kw,Z=Z:sp.CoxPH.fit(Z=Z,**kw)
        elif k.startswith('PO'):
            kw=dict(x=x1,c=c); 
            if 'late' in k: kw['tl']=late
            f=lambda kw=kw,Z=Z:sp.ProportionalOdds.fit(Z=Z,**kw)
        else:
            kw=dict(x=x1,c=c)
            if k=='right exact': kw['tie_method']='exact'
            if k=='efron late': kw['tl']=late
            if k=='breslow': kw['tie_method']='breslow'
            if k=='strata': kw['strata']=rng.integers(0,2,N)
            if k=='weights': kw['w']=rng.uniform(.2,3,N)
            if k=='dup covariate': Z=np.column_stack([Z,Z[:,0]])
            f=lambda kw=kw,Z=Z:sp.CoxPH.fit(Z=Z,**kw)
        yield '%d %s N=%d p=%d'%(s,k,N,p),f,B
