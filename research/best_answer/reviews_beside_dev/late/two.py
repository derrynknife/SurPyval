"""Right-truncated Gompertz, small samples of two-peaked kind: is the higher peak found, in every unit? Truth: the likelihood written out, profile over a grid of shapes, polished."""
import numpy as np,warnings,surpyval as sp,sys
from scipy.optimize import minimize_scalar
warnings.simplefilter("ignore"); part=int(sys.argv[1])
def L(a,x,tr):
    H=lambda t:(np.expm1(a*t)/a if a else t)
    hx=H(x); ht=H(tr)
    def f(lb): b=np.exp(lb); return -np.sum(lb+a*x-b*hx-np.log(-np.expm1(-b*ht)))
    c=np.linspace(-40,6,93)-np.log(max(ht.max(),1e-300)) ; v=[f(q) for q in c]; i=int(np.argmin(v)); r=minimize_scalar(f,bounds=(c[max(i-1,0)],c[min(i+1,92)]),method="bounded",options=dict(xatol=1e-10)); return -min(r.fun,v[i])
low={1e-3:0,1.:0,1e3:0}; lab={}; n=two=0
for s in range(part,240,2):
    r=np.random.default_rng([9500,s]); m=int(r.integers(6,14)); x=np.round(np.exp(r.normal(2,1.2,m)),1)+.1; x=x[x<190]; T=[200.,float(x.max()*r.uniform(1.02,3))][s//2%2]; tr=np.full(len(x),T) if s%3 else np.maximum(x*r.uniform(1.05,6,len(x)),x+1); sc=tr.max()
    g=np.unique(np.r_[-np.geomspace(1e-4,60,70),0,np.geomspace(1e-4,60,70)])/sc
    with np.errstate(all="ignore"): v=np.array([L(a,x,tr) for a in g]); v=np.where(np.isfinite(v),v,-1e9)
    pk=[i for i in range(1,len(g)-1) if v[i]>v[i-1] and v[i]>=v[i+1]]; two+=len(pk)>1; n+=1
    best=-1e9
    for i in pk:
        q=minimize_scalar(lambda a:-L(a,x,tr),bounds=(g[i-1],g[i+1]),method="bounded",options=dict(xatol=1e-9/sc)); best=max(best,-q.fun)
    top=max(best,v[0],v[-1])
    for k in low:
        try: f=sp.Gompertz.fit(x*k,tr=tr*k); l=-f.neg_ll()+len(x)*np.log(k); u=str(f.maximum)
        except Exception as e: l,u=None,"REF"
        lab[u]=lab.get(u,0)+1
        if u=="REF":
            if best>max(v[0],v[-1])+1e-3: print("refused",s,k,best,v[0],v[-1],len(pk))
        elif l<top-1e-4: low[k]+=1; print("LOWER",s,k,l,top,u,len(pk),f.params*k)
print(part,"samples",n,"two peaks",two,"lower",low,lab)
