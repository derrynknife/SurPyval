"""The far-out LogNormal AFT and PH values that differ, in 200 digits: which tree is nearer?"""
import json,numpy as np,mpmath as mp; mp.mp.dps=200
a,b=[json.load(open(f"rest/v_{t}.json")) for t in("m3","m4")]; D={p[0]:(p,q) for p,q in zip(a,b) if len(p)==6 and (p[4]!=q[4] or p[5]!=q[5]) and p[1]=="LogNormal" and p[2]!="PO"}
r=np.random.default_rng([271226,44]); n=16; w=[0,0]; cnt=0
src=open("rest/val2.py").read(); body=src[src.index("    nm=str("):src.index("    try:")]; pl=src[src.index("u=r.uniform"):src.index("v=float(regression")]
for q in range(1200):
    exec(body.replace("    nm=","nm=",1)); exec(pl)
    if q not in D: continue
    mu,s,g=[mp.mpf(float(v)) for v in p]; o,m=D[q]; assert o[3]==p.tolist(); t=mp.mpf(0)
    def lS(v,z):
        if v==np.inf: return -mp.inf
        k=mp.log(mp.mpf(float(v))); k=(k-mu+g*z)/s if kind=="AFT" else (k-mu)/s; y=mp.log(mp.erfc(k/mp.sqrt(2))/2); return y if kind=="AFT" else y*mp.exp(g*z)
    def ld(v,z):
        k=mp.log(mp.mpf(float(v))); y=(k-mu+g*z)/s if kind=="AFT" else (k-mu)/s; d=-y*y/2-mp.log(2*mp.pi)/2-mp.log(s)-k
        return d if kind=="AFT" else d+g*z+(mp.exp(g*z)-1)*mp.log(mp.erfc(y/mp.sqrt(2))/2)
    for i in range(n):
        z=mp.mpf(float(Z[i,0])); e=lS(tl[i],z); G=lambda v:mp.exp(lS(v,z)-e) if v!=np.inf else mp.mpf(0); den=1-G(tr[i])
        y=ld(x[i],z)-e if c[i]==0 else mp.log(G(x[i])-G(tr[i])) if c[i]==1 else mp.log(1-G(x[i])) if c[i]==-1 else mp.log(G(X[i,0])-G(X[i,1])); t-=y-mp.log(den)
    ds=[abs(float(mp.mpf(v[4])-t)) for v in(o,m)]; w=[max(p_,q_) for p_,q_ in zip(w,ds)]; cnt+=1
    if q in(331,848,1094,749): print(q,kind,p.tolist(),"off: before %.2g now %.2g"%tuple(ds))
print(cnt,"furthest off before, now",w)
