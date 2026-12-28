# solve=True with far ends: beside the search and 40,000 members, and beside the same rows without the end. seeds first
import warnings,collections,numpy as np,surpyval as sp,sys,time; warnings.simplefilter("ignore")
from surpyval.univariate.parametric.fitters import _truncated_maximum as T
C=collections.Counter(); bad=[]; end=time.time()+float(sys.argv[1])
for s in range(10**6):
    if time.time()>end: break
    r=np.random.default_rng([138,s]); nm=("Gumbel","GumbelLEV","Weibull")[s%3]; free=nm!="Weibull"; n=int(r.integers(4,10)); x=np.round(r.uniform(1,9,n),1); c=r.choice([0,0,1,-1],n); E=(1e5,1e8,1e18)[(s//3)%3]
    tl=np.where(r.random(n)<.4,np.round(x*.5,1),-np.inf if free else 0.); tr=np.where(r.random(n)<.7,E,np.round(x+r.uniform(.2,5,n),1)); t=np.c_[tl,tr]; D=getattr(sp,nm)
    try: f=D.fit(x,c=c,t=t,solve=True)
    except Exception as e: C[type(e).__name__,str(e)[:60]]+=1; continue
    C[f.maximum]+=1
    if f.maximum!="verified": continue
    d=sp.SurpyvalData(x,c=c,t=t); rows=T.truncated_rows(D,d); own=T.likelihood_at(D,d,f.params); mid,sp0=T.place_and_spread(D,f.params); S=10**r.uniform(-3,20 if free else 3,40000); P=np.where(r.random(40000)<.5,mid,5. if free else 1.6)+S*r.normal(size=40000)*10**r.uniform(-2,1.5,40000)
    v=T.log_likelihood_of(T._law_behind(D),rows,P,S); j=int(np.nanargmax(v)); g=D.fit(x,c=c,t=np.c_[tl,np.where(tr==E,np.inf,tr)]); lg=-float(D._neg_ll_func(d,*g.params,0.,0.,1.))
    if max(v[j],lg)>own+1e-6: bad.append((s,nm,"%g"%E,own,v[j],lg,f.params,g.params))
print(s,C); print("beaten",len(bad),bad[:5])
