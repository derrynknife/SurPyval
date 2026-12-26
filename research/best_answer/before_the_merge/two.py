import warnings,numpy as np,surpyval as sp,collections,sys,time
warnings.simplefilter('ignore'); T=time.time()
for f in ('ExpoWeibull','GeneralizedGamma'):
    C=collections.Counter(); ex={}
    for s in range(400):
        if time.time()-T>(55 if f[0]=='E' else 110): break
        r=np.random.default_rng([77,s]); n=int(r.integers(4,15)); x=np.round(np.sort(10*r.weibull(1.5,n)),2)+.01
        c=np.ones(n,int); c[r.choice(n,2,replace=False)]=0
        try: m=getattr(sp,f).fit(x,c=c); k=m.maximum+' exists=%s'%getattr(m,'maximum_exists','-')
        except Exception as e: k=type(e).__name__+' '+str(e)[:70]; m=None
        C[k]+=1
        if m is not None: ex.setdefault(k,[]).append((s,[float('%.3g'%p) for p in m.params]))
    print(f,C)
    for k in ex: print('  ',k,ex[k][:4])
