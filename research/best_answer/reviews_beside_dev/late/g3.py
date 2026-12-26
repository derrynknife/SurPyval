import numpy as np,warnings,surpyval as sp; warnings.simplefilter("ignore")
s=20; r=np.random.default_rng([9140,s]); n=[12,40,150][s%3]; a=[.1,.02,-.03,1.][r.integers(4)]; E=r.exponential(1,n)/.05; arg=1+a*E; y=np.where(arg>0,np.log(np.maximum(arg,1e-300))/a,200.); far=[0,0,300.][r.integers(3)]; x=far+np.minimum(y,200.); q=np.quantile(x,.85); x=x[x<=q]
print(n,x.min(),x.max(),q)
for sh in (0,250,290,300):
    try: m=sp.Gompertz.fit(x-sh,tr=q-sh); print("ages less",sh,m.params,-m.neg_ll(),m.maximum)
    except Exception as e: print(sh,str(e)[:200])
r=np.random.default_rng(1); x=300+np.round(np.log1p(.1*r.exponential(1,60)/.05)/.1,2); x=np.sort(x)[:50]; w=x[-1]+.01
for sh in (0,300):
    m=sp.Gompertz.fit(x-sh,tr=w-sh); print("simple, less",sh,m.params,-m.neg_ll(),m.maximum)
