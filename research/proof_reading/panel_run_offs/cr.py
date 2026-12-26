"""ParametricCompetingRisks with windows: the same."""
import sys,json,time,warnings,numpy as np,surpyval as sp
seed,a,b=map(int,sys.argv[2:5]); out=[]
for i in range(a,b):
    r=np.random.default_rng([seed,i]); law=[sp.Weibull,sp.LogNormal,sp.LogLogistic,sp.Normal,sp.Gumbel][i%5]; n=int(r.integers(4,14)); wd=r.choice([1.,2.,.5]); T=np.c_[5*r.weibull(r.choice([1.,3,15]),n)+.1,5*r.weibull(r.choice([1.,3]),n)+.1]; t=T.min(1); e=np.where(T[:,0]<T[:,1],"a","b").tolist(); lo=np.floor(t/wd)*wd; x=np.c_[lo,lo+wd]; c=np.full(n,2); 
    for j in range(n):
        if r.random()<[0,.3,.3][i%3]: x[j]=lo[j]; c[j]=1; e[j]=None
        elif r.random()<[0,0,.3][i%3]: x[j]=t[j]; c[j]=0
    t0=time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=sp.ParametricCompetingRisks.fit(x.tolist(),e,c=c.tolist(),dist=law); rec=[m.maximum,float(m.neg_ll()),{k:[float(z) for z in v.params] for k,v in m.models.items()}]
        except Exception as ex: rec=[type(ex).__name__,None,str(ex)[:150]]
    out.append([i,law.name,*rec,[str(v.message)[:300] for v in w if "fewer than" not in str(v.message)],time.time()-t0,x.tolist(),e,c.tolist()])
json.dump(out,open(sys.argv[1],"w"))
