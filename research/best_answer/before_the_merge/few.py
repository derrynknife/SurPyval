import warnings,numpy as np,surpyval as sp,collections,time,sys
warnings.simplefilter('ignore')
for f in ('ExpoWeibull','GeneralizedGamma'):
    C=collections.Counter(); ex={}; T=time.time(); most=(0,)
    for s in range(400):
        if time.time()-T>50: break
        r=np.random.default_rng([77,s]); n=int(r.integers(4,15)); x=np.round(np.sort(10*r.weibull(1.5,n)),2)+.01
        c=np.ones(n,int); c[r.choice(n,2,replace=False)]=0; t=time.time()
        try: m=getattr(sp,f).fit(x,c=c); k=m.maximum+' exists=%s'%getattr(m,'maximum_exists','-')
        except Exception as e: k=type(e).__name__+' '+str(e)[:200]; k=k[:20]+(' count' if 'too few to pin' in k else ' law'); m=None
        most=max(most,(round(time.time()-t,1),s)); C[k]+=1
        if m is not None: ex.setdefault(k,[]).append((s,[float('%.3g'%p) for p in m.params]))
    print(f,dict(C),'slowest',most,ex)
