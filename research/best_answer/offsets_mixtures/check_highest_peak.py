import surpyval as s,numpy as np,time,warnings,sys; warnings.simplefilter('ignore')
from collections import Counter
from surpyval.univariate.parametric.fitters.offset_profile import highest_peak
rng=np.random.default_rng(int(sys.argv[1])); t0=time.time(); st=Counter(); tm=[0,0]; k=0
while time.time()-t0<30:
    n=int(rng.integers(4,60)); x=rng.weibull(rng.choice([1.2,2,3.5]),n)*10+3
    if rng.random()<.3: x=np.round(x)
    u=rng.random(n); c=np.where(u<[0,.4,.3][rng.integers(3)],1,0)
    if (c==0).sum()<3: continue
    hr=float(rng.choice([1,1,2.5]))
    name=str(rng.choice(['Weibull','LogNormal','LogLogistic'])); d=getattr(s,name)
    t=time.time()
    try: m=d.fit(x,c=c,offset=True,hr=hr)
    except Exception as e: st[name,type(e).__name__]+=1; continue
    t1=time.time(); v=highest_peak(d,m.surv_data,(m.gamma,m.params),hr); t2=time.time(); tm[0]+=t1-t; tm[1]+=t2-t1; k+=1
    if v is None: st[name,m.maximum,None]+=1; print('None',name,hr,x.tolist(),c.tolist()); continue
    diff=None if v.log_likelihood is None else v.log_likelihood+m._neg_ll
    if diff is not None and not np.isfinite(m._neg_ll): diff=np.inf
    w='-' if v.peaks==0 else 'top' if v.short_by is not None and v.short_by<1e-6 else f'same {v.short_by}'if abs(diff)<1e-6 else 'BETTER' if diff>0 else 'LOWER'
    st[name,m.maximum,v.peaks,v.above_the_limit,w]+=1
    if v.peaks and w!='top': print(name,m.maximum,v,m.gamma,m.params,m._neg_ll,'hr',hr,x.tolist()if n<12 else n)
for a in sorted(st,key=str): print(a,st[a])
print(k,tm)
