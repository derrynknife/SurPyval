"""Competing causes, one or both found mostly in the first window: ends, labels; for a fit told to have run off, a search of my own."""
import sys,json,time,warnings,numpy as np,surpyval as sp
from surpyval.univariate.competing_risks.parametric import _interval_likelihood as J
a,b,own=int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); out=[]; hold={}
if hasattr(J,"settled"):
    old=J.settled
    def s2(causes,dists,data,search,rows): r=old(causes,dists,data,search,rows); hold.update(data=data,dists=dists); return r
    J.settled=s2
L=[sp.Weibull,sp.LogNormal,sp.LogLogistic]
for i in range(a,b):
    r=np.random.default_rng([20461301,i]); d={"a":L[int(r.integers(3))],"b":L[int(r.integers(3))]}; n=int(r.integers(5,16)); wd=float(r.choice([1,2,4])); x,e,c=[],[],[]
    for _ in range(n):
        k="b" if r.random()<.45 else "a"; u=r.random(); t=5*r.weibull([.4,1.5,1.][i%3]); 
        if k=="b" and r.random()<[1,.9,.75][i%3]: lo=0.
        else: lo=np.floor(t/wd)*wd
        if u<.2: x.append([round(t,1)+.1]*2); c.append(1); e.append(None)
        elif u<.3 and i%2: x.append([round(t,1)+.1]*2); c.append(0); e.append("a")
        else: x.append([lo,lo+wd]); c.append(2); e.append(k)
    if len(set(e)-{None})<2: continue
    t0=time.time(); hold.clear()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=sp.ParametricCompetingRisks.fit(np.array(x),np.array(e,dtype=object),c=c,dist=d); rec=[m.maximum,float(m.neg_ll()),[np.asarray(m.models[k].params).tolist() for k in "ab"]]
        except Exception as z: rec=[type(z).__name__,None,str(z)[:150]]
    dt=time.time()-t0; mine=None
    if own and rec[0]=="no finite maximum" and hold:
        D=hold["data"]; best=np.inf; q=np.random.default_rng(1); med=max(np.median(np.array(x)[:,1]),.1)
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            for _ in range(6):
                th=[]
                for k in "ab": s=10**q.uniform(-.5,.8); m0=med*10**q.uniform(-1,1); th+= [np.log(m0),1/s] if d[k] is sp.LogNormal else [m0,s]
                try: g=J._search(D,np.array(th))
                except Exception: continue
                if g is not None and np.isfinite(g.neg_ll) and g.neg_ll<best: best=float(g.neg_ll); at=np.asarray(g.theta).tolist(); ran=g.maximum
        mine=[best,ran,at] if np.isfinite(best) else None
    out.append([i,d["a"].name+"-"+d["b"].name,*rec,[str(v.message)[:260] for v in w if "fewer than" not in str(v.message)],dt,mine])
    json.dump(out,open(sys.argv[1],"w"))
json.dump(out,open(sys.argv[1],"w"))
