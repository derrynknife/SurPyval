import sys,json,warnings,numpy as np,surpyval as sp
from collections import Counter
src=open("weibull_f0.py").read().split("for seed in range(int")[0]; a=sys.argv; sys.argv=["x","0","0"]; exec(src); sys.argv=a
from surpyval.univariate.parametric._maximum_exists import read_data
from surpyval.univariate.parametric.fitters.promotion_time_proof import edge_of
warnings.simplefilter("ignore"); D=sp.PromotionTime(sp.Weibull)
if a[1]=="fits":
    src=open("promo.py").read(); src=src[src.index("def sets"):src.index("for n,d in sets")]; exec(src); dd=dict(sets())
    for r in map(json.loads,open("promo_new.json")):
        if r["f"]!="Weibull": continue
        d=dd[r["name"]]; x=np.asarray(d["x"],float); c=np.asarray(d["c"])
        if x.ndim==2 or not np.isin(c,(0,1)).all() or np.unique(x[c==0]).size<2: continue
        e=np.asarray(d.get("tl",np.zeros(x.size)),float); top,b,s,_=truth(x,c==0,e)
        w=r.get("err") or r["max"]; bad=(w=="NoFiniteMaximumError")==(s>0) if w in("NoFiniteMaximumError","verified") else False
        C[(w,"best" if s>0 else "none")]+=1
        if bad or (w=="no finite maximum" and s>0): print(r["name"],w,"s %.3g"%s,"ll",r.get("ll"),"top",top)
    for k,v in C.items(): print(k,v)
elif a[1]=="many":
    near=[]
    for seed in range(int(a[2]),int(a[3])):
        rng=np.random.default_rng([seed,62]); N=int(rng.choice([3,5,8,20])); 
        if seed%3==0: x=np.round(np.r_[rng.weibull(6,N)*2,rng.weibull(6,N)*rng.choice([10,40])]+.05,2)   # two crowds
        else: x=np.round(rng.weibull(rng.choice([.6,1.6,5]),N)*10+.05,2)
        f=rng.random(x.size)<rng.choice([.4,.8,1.]); 
        if np.unique(x[f]).size<2: continue
        n=rng.choice([1.,1.,3.,50.],x.size); R=int(rng.integers(0,3)); x=np.r_[x,np.full(R,x.max()*rng.uniform(.5,1.6))]; f=np.r_[f,np.zeros(R,bool)]
        z=np.zeros(x.size); top,b,s,pk=truth(x,f,z); A=read_data(D,sp.SurpyvalData(x,1-f.astype(int))); w="refused" if A.refusal else "limit" if A.limit else "a maximum"
        C[(w,"best" if s>0 else "none",)]+=1; C["peaks",pk]+=1
        if w=="refused": near.append(s)
        if w=="refused" and s>0 or w=="a maximum" and s<=0: print("WRONG",w,s,b,x.tolist(),f.tolist())
    print(dict(C),"nearest refused s",max(near,default=None))
else:
    for seed in (0,1,3):
        rng=np.random.default_rng([seed,61]); N=int(rng.choice([6,15,40])); x=np.round(rng.weibull(1.6,N)*10+.05,2); f=rng.random(N)<.7
        top,b,s,_=truth(x,f,np.zeros(N)); E=edge_of(D,x,f,np.ones(N)); 
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter("always")
            try: m=D.fit(x,c=1-f.astype(int)); print(seed,m.maximum,m.params,"ll %.9f top %.9f edge %.9f"%(-m.neg_ll(),top,E.log_likelihood),"slope",E.slope,"s",s,[str(w.message)[:260] for w in W],"exists",getattr(m,"maximum_exists",None)); print(m.maximum_check())
            except Exception as z: print(seed,"refused",s,E.slope)
