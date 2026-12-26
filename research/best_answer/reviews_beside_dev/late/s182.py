import numpy as np,surpyval as sp,warnings; warnings.simplefilter("ignore")
s=182; r=np.random.default_rng([9500,s]); m=int(r.integers(6,14)); x=np.round(np.exp(r.normal(2,1.2,m)),1)+.1; x=x[x<190]; T=[200.,float(x.max()*r.uniform(1.02,3))][s//2%2]; tr=np.full(len(x),T) if s%3 else np.maximum(x*r.uniform(1.05,6,len(x)),x+1)
print(x.tolist(),tr[:3])
for k in (.001,.01,.1,.5,1,2,7,30,1000):
    f=sp.Gompertz.fit(x*k,tr=tr*k); print(k,round(-f.neg_ll()+len(x)*np.log(k),5),f.params*k,f.maximum)
