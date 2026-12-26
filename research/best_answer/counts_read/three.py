import surpyval as sp,numpy as np,warnings,time
from ref import search
warnings.simplefilter('ignore'); T=time.time(); s=0; un=0; hits=[]
while time.time()-T<55:
    rng=np.random.default_rng([3303,s]); s+=1
    k=int(rng.integers(3,9)); x=np.append(rng.gamma(3,1,int(rng.integers(3,8))),10.**rng.uniform(-4,-.5,k-1)).round(5); n=np.append(rng.integers(5,60,len(x)-k+1),rng.integers(1,4,k-1))
    m2=sp.Hypoexponential.fit(x,n=n,stages=2)
    if m2.maximum=='verified': continue
    un+=1; m3=sp.Hypoexponential.fit(x,n=n,stages=3); d=dict(xl=x,xr=x,c=np.zeros(len(x),int),n=n,opt={})
    b=search('H',d,starts=12)[0]
    if m3.maximum_exists and -m3.neg_ll()<b-1e-6: hits.append((s-1,x.tolist(),n.tolist(),'two',m2.params.tolist(),-m2.neg_ll(),m2.maximum,'three',m3.params.tolist(),-m3.neg_ll(),m3.maximum,'true best two',b))
print('three stages: tried',s,'two not verified',un,'exists said while below the best two',len(hits)); [print('  ',h) for h in hits[:3]]
