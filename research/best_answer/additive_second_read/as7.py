# mixtures and change points: two lines about the maximum in a real fit? small samples, seeds first; and read back
import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp, collections, time
from surpyval.recurrent import CrowAMSAA
C=collections.Counter(); ex={}; t=time.time()
for s in range(400):
    if time.time()-t>85: break
    r=np.random.default_rng([110,s]); n=int(r.integers(4,14)); x=np.where(r.random(n)<.5,r.weibull(3,n),10*r.weibull(3,n))
    if s%3==0: x=np.round(x)+.5
    c=(r.random(n)<r.choice([0,.4])).astype(int)
    try: m=sp.MixtureModel.fit(x=x,c=c,dist=sp.Weibull if s%2 else sp.Normal,m=2)
    except Exception as e: C[repr(e)[:50]]+=1; continue
    k=sum(l.startswith("Maximum") for l in repr(m).splitlines()); C[m.maximum,bool(m._no_highest_point),k]+=1; ex.setdefault((m.maximum,k),s)
    b=sp.from_dict(m.to_dict()); C["read back differs",sum(l.startswith("Maximum") for l in repr(b).splitlines())!=k]+=1
for k,v in C.items(): print(v,k)
print(ex)
