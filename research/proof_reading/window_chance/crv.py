"""Causes with small shapes, inspected: where the search ends on two trees."""
import sys,json,time,warnings,numpy as np,surpyval as sp; out=[]
for i in range(int(sys.argv[2]),int(sys.argv[3])):
    r=np.random.default_rng([20461262,i]); law=[sp.Weibull,sp.LogLogistic,sp.LogNormal,sp.Gamma][i%4]; n=int(r.integers(8,40)); s=r.uniform(.02,.3,2); T=np.c_[5*r.weibull(s[0],n),5*r.weibull(s[1],n)]; t=np.minimum(T.min(1),1e6); e=np.where(T[:,0]<T[:,1],"a","b").tolist(); g=np.r_[0,1,2,5,10,20,50]; k=np.searchsorted(g,t); x=[[float(g[max(j-1,0)]),float(g[max(j,1)])] if j<len(g) else [50.,50.] for j in k]; c=[2 if j<len(g) else 1 for j in k]; e=[v if j<len(g) else None for v,j in zip(e,k)]
    if len({v for v in e if v})<2: continue
    t0=time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try: m=sp.ParametricCompetingRisks.fit(x,e,c=c,dist=law); out.append([i,law.name,m.maximum,float(m.neg_ll()),{k:[float(z) for z in v.params] for k,v in m.models.items()},[],time.time()-t0,x,e,c])
        except Exception as ex: out.append([i,law.name,type(ex).__name__,None,str(ex)[:80],[],time.time()-t0,x,e,c])
json.dump(out,open(sys.argv[1],"w"))
