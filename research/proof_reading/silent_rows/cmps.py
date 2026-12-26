import json,collections,numpy as np,glob,sys
g=lambda t:sum((json.load(open(f"L_{t}_{a}.json")) for a in (0,200)),[])
a,b=g("dev"),g("s2"); d=np.array([q[2]-p[2] for p,q in zip(a,b)])
print(len(a),"dev",collections.Counter(p[1] for p in a),"branch",collections.Counter(p[1] for p in b))
print("branch lower by >1e-5:",(d>1e-5).sum(),"sum",d[d>1e-5].sum(),"max",d.max(),"| dev lower:",(d<-1e-5).sum(),"sum",-d[d<-1e-5].sum(),"max",-d.min())
print(collections.Counter((p[1],q[1],"lower" if e>1e-5 else "higher" if e<-1e-5 else "same") for p,q,e in zip(a,b,d)))
