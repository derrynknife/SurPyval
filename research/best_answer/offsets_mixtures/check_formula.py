import surpyval as s,numpy as np,time,warnings,sys; warnings.simplefilter('ignore')
from collections import Counter
from surpyval.univariate.parametric.fitters.offset_formula import formula_peak
rng=np.random.default_rng(int(sys.argv[1])); t0=time.time(); st=Counter(); tm=[0,0]; k=0
while time.time()-t0<25:
    n=int(rng.integers(3,80)); x=rng.weibull(rng.choice([1.2,2,3.5]),n)*10+3
    if rng.random()<.3: x=np.round(x)
    if np.ptp(x)==0: continue
    name=str(rng.choice(['Gamma','InverseGaussian'])); d=getattr(s,name)
    t=time.time()
    try: m=d.fit(x,offset=True); mm=m.maximum; ll=-m._neg_ll; D=m.surv_data
    except Exception as e: m=None; mm=type(e).__name__; D=s.SurpyvalData(x); ll=np.nan
    t1=time.time(); v=formula_peak(d,D); t2=time.time(); tm[0]+=t1-t; tm[1]+=t2-t1; k+=1
    w=None; diff=None
    if v and v.gamma is not None:
        L=-float(d._neg_ll_func(D,*v.params,v.gamma,0.,1.)); diff=L-ll
        w='same' if abs(diff)<1e-6 else 'BETTER' if diff>0 else 'LOWER' if diff<0 else 'nan'
    st[name,mm,v and (v.peaks,v.rises_from_the_limit,v.highest),w]+=1
    if w not in('same',None): print(name,mm,v,diff,m and (m.gamma,m.params),x.tolist()if n<12 else n)
for a in sorted(st,key=str): print(a,st[a])
print(k,tm)
