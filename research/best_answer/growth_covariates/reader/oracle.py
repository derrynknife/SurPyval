"""Best over the shapes, against the limit, by a Poisson regression at each shape: independent of the package."""
import json,glob
import numpy as np
from collections import Counter
import gbase
from scipy.optimize import minimize
from scipy.integrate import quad
np.seterr(all="ignore")
def G(q,s,a,b):   # integral of the shape's rate, and log rate, times in units of the longest
    if q=="GoelOkumoto": return (np.exp(-s*a)-np.exp(-s*b))/s if s>1e-9 else (b-a)-s*(b*b-a*a)/2
    if q=="YamadaDelayedS":
        F=lambda t: (1+s*t)*np.exp(-s*t)/s**2
        return F(a)-F(b) if s>1e-3 else (b*b-a*a)/2-s*(b**3-a**3)/3+s*s*(b**4-a**4)/8
    if q=="RayleighDefects": return (np.exp(-s*a*a/2)-np.exp(-s*b*b/2))/s if s>1e-9 else (b*b-a*a)/2-s*(b**4-a**4)/8
    if q=="MusaOkumoto": return (np.log1p(s*b)-np.log1p(s*a))/s if s>1e-9 else (b-a)-s*(b*b-a*a)/2
def lr(q,s,x): return {"GoelOkumoto":-s*x,"YamadaDelayedS":np.log(x)-s*x,"RayleighDefects":np.log(x)-s*x*x/2,"MusaOkumoto":-np.log1p(s*x)}[q]
def poisson(span,Z,ne,ze):  # max over alpha, beta of sum(alpha+beta z) - sum(span e^(..)); None if separated
    zc=Z-Z.mean(); sd=zc.std()
    if sd==0: return -(N:=ne)+ne*np.log(ne/span.sum())
    zc=zc/sd; sz=((ze-Z.mean())/sd).sum()
    f=lambda b: ne*np.log(np.sum(span*np.exp(b*zc)))-b*sz
    b=0.
    for _ in range(300):
        w=span*np.exp(b*zc-np.max(b*zc)); w/=w.sum(); mu=(w*zc).sum(); v=(w*zc*zc).sum()-mu*mu
        st=(sz-ne*mu)/(ne*v+1e-300); b+=np.clip(st,-1,1)
        if abs(b)>200: return None
        if abs(st)<1e-13: break
    return -ne+ne*np.log(ne)-f(b)
def truth(q,s_):
    sh,x,i,c,tl,z,m=gbase.data(s_); L=x.max(); ev=c==0; a=np.zeros(m); b=np.zeros(m)
    for u in range(m): a[u]=tl[i==u][0]/L; b[u]=x[(i==u)&(c==1)][0]/L
    xe=x[ev]/L; ze=z[i[ev]]; n=xe.size
    if n==0: return None
    counts=sh=="counts"
    if counts:
        w=1./int(4+s_%5); k=np.ceil(xe/w-1e-9)-1; lo,hi=k*w,(k+1)*w
    def g(s):
        P=poisson(G(q,s,a,b),z,n,ze)
        if P is None: return None
        return P+(np.sum(np.log(G(q,s,lo,hi))) if counts else np.sum(lr(q,s,xe)))
    g0=g(0.); 
    if g0 is None: return "separated"
    grid=10.**np.linspace(-7,9 if q=="MusaOkumoto" else 2.7,900); v=np.array([g(s) if g(s) is not None else np.nan for s in grid]); j=np.nanargmax(v)
    return dict(gain=float(v[j]-g0),at=float(grid[j]),end=bool(j>=len(grid)-2),late=bool(a.min()>0))
B={(d["name"],d["seed"]):d for f in glob.glob("g2.*") for d in map(json.loads,open(f))}
T=Counter(); bad=[]
for (q,s),d in sorted(B.items()):
    if q not in("GoelOkumoto","YamadaDelayedS","RayleighDefects","MusaOkumoto"): continue
    t=truth(q,s)
    if t is None or t=="separated": T[(q,"separated by the oracle",d["max"][:32])]+=1; continue
    has="runs to the far end" if t["end"] else ("best, gain>1e-6" if t["gain"]>1e-6 else ("best, tiny" if t["gain"]>1e-10 else "none"))
    T[(q,has,d["max"][:32])]+=1
    if (has.startswith("best, gain") and (d["max"].startswith("RAISES") or d["max"]=="no finite maximum")) or (has=="none" and d["max"] in("verified","not proven")): bad.append((q,s,d["shape"],has,t,d["max"],d.get("msg","")[:130],d["p"],d["warn"][:1]))
for k,v in sorted(T.items()): print(v,k)
for b in bad: print(b)
