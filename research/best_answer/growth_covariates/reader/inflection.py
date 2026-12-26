import json,glob,numpy as np
from collections import Counter
import gbase
src=open("oracle.py").read(); exec(src[src.index("def poisson"):src.index("def truth")])
np.seterr(all="ignore")
F=lambda t,b,psi: -np.expm1(-b*t)/(1+psi*np.exp(-b*t))
def lf(t,b,psi): return np.log(b)+np.log1p(psi)-b*t-2*np.log1p(psi*np.exp(-b*t))
B={(d["name"],d["seed"]):d for f in glob.glob("g2.*")+glob.glob("gb.*") for d in map(json.loads,open(f))}
bs=np.r_[1e-7,10.**np.linspace(-2,2.3,130)]; ps=np.r_[-1+10.**np.linspace(-4,0,14),10.**np.linspace(-2,5,90),1e13]
T=Counter(); out=[]
for (q,s),d in sorted(B.items()):
    if q!="InflectionS" or d["max"].startswith("RAISES"): continue
    sh,x,i,c,tl,z,m=gbase.data(s)
    if sh in("counts","late") or d["max"]!="no finite maximum": continue
    L=x.max(); ev=c==0; a=np.array([tl[i==u][0]/L for u in range(m)]); b_=np.array([x[(i==u)&(c==1)][0]/L for u in range(m)]); xe=x[ev]/L; ze=z[i[ev]]; n=xe.size
    if n==0: continue
    g=np.array([[ (lambda P:-np.inf if P is None else P+lf(xe,b,p).sum())(poisson(np.maximum(F(b_,b,p)-F(a,b,p),1e-300),z,n,ze)) for p in ps] for b in bs])
    g=np.where(np.isfinite(g),g,-np.inf); j=np.unravel_index(g.argmax(),g.shape); edge=j[0] in(0,len(bs)-1) or j[1]>=len(ps)-2 or j[1]==0
    lim=max(g[:,-1].max(),g[0].max()); inn=g[1:,:-1]; k=np.unravel_index(inn.argmax(),inn.shape); print(s,sh,"inside less the limits: %.5f"%(inn.max()-lim),"at b %.3g psi %.3g"%(bs[1+k[0]],ps[k[1]]),"fit less the limits: %.5f"%(-d["nll"]+n*np.log(L)-lim),[round(v,4) for v in d["p"]])
