import surpyval as sp,numpy as np,warnings,time,sys
from surpyval.univariate.parametric.optimised_fit import OptimisedFitMixin as O
from collections import Counter
np.seterr(all="ignore");rng=np.random.default_rng([91,int(sys.argv[1])]);C=Counter();T=time.time();calls=[0];o=O._starts_by_data
def w(self,d):
    calls[0]+=1; C["called",self.name]+=1
    return o(self,d)
O._starts_by_data=w
F=sys.argv[3].split(",");shown=0
while time.time()-T<float(sys.argv[2]):
    n=int(rng.integers(2,7)); x=np.round(rng.uniform(1,30,n)); 
    c=rng.choice([1,-1,0],n,p=[.45,.45,.1]); cnt=rng.integers(1,35,n); X=np.column_stack([x,x])
    kw={}
    m=rng.integers(4)
    if m==1: kw["tl"]=np.floor(x*rng.uniform(.3,.95,n))
    if m==2: kw["tr"]=np.ceil(x*rng.uniform(1.05,2,n))
    if m==3: c=rng.choice([0,-1],n)
    ini=rng.random()<.6
    for k in F:
        C["fits"]+=1
        if k=="Beta": continue
        f=getattr(sp,k); b0=calls[0]; q=dict(kw)
        if ini: q["init"]=[float((rng.normal()*10**rng.uniform(0,4)) if lo is None else 10**rng.uniform(-4,5) if hi is None else rng.random()) for lo,hi in f.bounds]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try: M=f.fit(X,c=c,n=cnt,**q); r=(M.maximum,getattr(M,"_stopped_short",""))
            except Exception as e: r=(type(e).__name__,str(e)[:60])
        if calls[0]>b0:
            C[k,"init" if ini else "",*r]+=1
            if "Error" in r[0] and shown<6: shown+=1; print(k,x.tolist(),c.tolist(),cnt.tolist(),q,r)
for q in sorted(C.items(),key=str): print(q,flush=True)
