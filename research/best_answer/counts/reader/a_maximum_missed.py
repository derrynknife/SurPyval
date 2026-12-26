import json,sys,numpy as np,surpyval as sp,warnings,mpmath as mp
from surpyval.univariate.parametric import _negative_binomial_windows as nb
src=open("unusual.py").read().split("rows=list")[0]; sys.argv=["x","y","0","1"]; exec(src); D=dict(sets()); d=D["nb-late2"]; print({k:list(v) for k,v in d.items()})
S=sp.SurpyvalData(**d); R=nb.windowed(S); print(nb.edges(R)); 
with warnings.catch_warnings(record=True) as W:
    warnings.simplefilter("always"); m=sp.NegativeBinomial.fit(**d)
print(m.params,m.neg_ll(),m.maximum,[str(w.message)[:300] for w in W])
for L in (-9.,-8.95626301856035,-8.9562040071): print("member_above",L,nb.member_above(S,L))
a=np.exp(1.35351263); q=np.exp(-np.exp(1.84914547)); r=a/q; print("member r,p",r,1-q,"model ll",-sp.NegativeBinomial.from_params([r,1-q]).neg_ll() if 0 else "")
mp.mp.dps=40
def ll(a,q):
    o=mp.mpf(0)
    for x,c,tl in zip(d["x"],d["c"],d["tl"]):
        y,e=int(x)-1,int(tl); f=[mp.mpf(1)]; 
        for j in range(0,400): f.append(f[-1]*(a+q*j)/(j+1))
        o+=mp.log((f[y] if c==0 else mp.fsum(f[y+1:]) if c==1 else mp.fsum(f[e:y+1]))/mp.fsum(f[e:]))
    return o
print("exact member",mp.nstr(ll(mp.mpf(a),mp.mpf(q)),12)); mu=nb.edges(R)[0].value
print("Poisson",max((ll(mp.mpf(mu*(1+k*1e-4)),mp.mpf(0)),mu*(1+k*1e-4)) for k in range(-3,4)))
print("shortfall there",nb.shortfall(S,[r,1-q]))
print("over v:",[(v,round(max(float(R.at(np.array([u]),np.array([v]))[0][0]) for u in np.linspace(1.34,1.37,61)),8)) for v in (-200,-12,-9,-7,-6.36,-5,-4,-3)])
