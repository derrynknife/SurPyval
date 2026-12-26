import numpy as np,surpyval as sp,warnings
s=252; r=np.random.default_rng([6161,s]); n=int(r.choice([6,9,14,25,60],p=[.2,.3,.25,.15,.1])); p=int(r.choice([1,2],p=[.8,.2])); far=float(r.choice([0,20,60,300,-100],p=[.1,.25,.25,.25,.15]))
core=r.random()<.7; fam=str(r.choice(['LogLogistic','Logistic'])); 
x=np.round([r.weibull(1.5,n)*10+1,np.exp(r.normal(1,.5,n)),np.abs(r.normal(20,5,n))+.1][s%3],1)+.1; c=(r.random(n)<.2).astype(int); Z=np.round(r.normal(size=(n,p)),1) if r.random()<.6 else r.integers(0,2,(n,p)).astype(float)
if r.random()<.3: Z[np.argmin(x),0]=-6.; c[np.argmin(x)]=0
Z=Z+far; print(fam,x.tolist(),Z.tolist(),c.tolist())
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always'); m=sp.PH(getattr(sp,fam)).fit(x,Z,c=c); print(m); print([str(q.message)[:300] for q in w])
    if hasattr(m,'maximum_check'): print(m.maximum_check())
