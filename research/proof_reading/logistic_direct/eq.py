import numpy as np,surpyval as sp,warnings; warnings.simplefilter("ignore"); print(sp.__file__)
for i in range(12):
    q=np.random.default_rng([78,i]); n=40; a=np.exp(1.5+.3*np.log(1/q.random(n)-1)); b=q.random(n)*3; c=(q.random(n)<.2)*1
    for G in("LogLogistic","Logistic"):
        try: m=sp.Equivalence(getattr(sp,G)).fit(a,b,c=c); print(i,G,repr(float(m.neg_ll()))[:14],str(m.maximum),np.round(np.asarray(m.params,float),5).tolist())
        except Exception as e: print(i,G,type(e).__name__,str(e)[:70])
