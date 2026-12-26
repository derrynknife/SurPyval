import warnings,numpy as np,surpyval as sp,collections,time
from surpyval.utils.no_maximum import fit_anyway
warnings.simplefilter('ignore'); T=time.time(); C=collections.Counter(); ex=[]; ey=[]
for s in range(3000):
    if time.time()-T>150: break
    r=np.random.default_rng([66,s]); n=int(r.choice([8,15,30])); x=np.round(10*[r.weibull(1.5,n),r.lognormal(0,.5,n),r.beta(2,3,n)][s%3],2)+.01
    for f in ('GeneralizedGamma','ExpoWeibull'):
        for cens in (0,1):
            kw=dict(x=x) if not cens else dict(x=np.minimum(x,np.quantile(x,.75)),c=(x>np.quantile(x,.75))*1)
            D=getattr(sp,f)
            try: m=D.fit(**kw); k=m.maximum+' '+str(m.maximum_exists); 
            except ValueError:
                k='refused'
                with fit_anyway():
                    try: m=D.fit(**kw); k+=' (would be: '+m.maximum+')'
                    except Exception as e: k+=' '+type(e).__name__
                if 'local' in k or 'not proven' in k: ex.append((f,cens,s,m.params.tolist()))
            if k=='local maximum False': ey.append((f,cens,kw['x'].tolist() if n==8 else n,s))
            C[f,cens,k]+=1
for k,v in sorted(C.items()): print(k,v)
print(ex[:5]); print(ey[:4])
