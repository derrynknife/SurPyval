import sys,time,numpy as np, surpyval as sp
from collections import Counter
from surpyval.univariate.parametric.fitters.plot_proof import straightest
np.seterr(all="ignore"); rng=np.random.default_rng(int(sys.argv[1])); t0=time.time(); C=Counter(); bad=[]
D={"Weibull":lambda p:np.log(-np.log1p(-p)),"LogNormal":__import__("scipy.stats",fromlist=["norm"]).norm.ppf,"LogLogistic":lambda p:np.log(p/(1-p))}
def cor(x,y,g):
    u=np.log(x[None]-g[:,None]); u-=u.mean(1,keepdims=True); v=y-y.mean(); return u@v/np.sqrt((u*u).sum(1)*(v@v))
while time.time()-t0<45:
    nm=list(D)[sum(C.values())%3]; k=int(rng.integers(3,14)); x=np.sort(np.round(np.exp(rng.normal(0,rng.choice([.05,.5,2]),k)),3))
    if rng.random()<.4: x=np.sort(np.round(rng.normal(20,3,k),2)); 
    if len(set(x))<3: continue
    p=np.sort(rng.random(k)) if rng.random()<.3 else (np.arange(1,k+1)-.3)/(k+.4)
    y=D[nm](p); w=np.ptp(x); d=w*np.logspace(-14,6,6000); c=cor(x,y,x[0]-d); far=cor(x,y,np.array([x[0]-1e7*w]))[0]
    v=y-y.mean(); z=x-x.mean(); lim=z@v/np.sqrt(z@z*(v@v)); i=int(np.argmax(c[d<3e4*w])); top=c[i]
    g=x[0]-d[i]*np.exp(rng.normal(0,rng.choice([0,.01,.5,2])))
    f=straightest(getattr(sp,nm),x,y,g); own=cor(x,y,np.array([g]))[0]
    if f is None: C["None"]+=1; continue
    C[(f.exists,f.better is not None)]+=1
    if f.exists is False and top>lim+1e-11: bad.append(("false none",nm,x.tolist(),top-lim,float(d[i]/w)))
    if f.exists and f.short_by is not None and top>own+f.short_by+1e-10: bad.append(("ceiling",nm,x.tolist(),top,own,f))
    if f.exists and f.better is None and f.short_by is not None and top>own+1e-6: bad.append(("off",nm,x.tolist(),top-own))
print("mpp",dict(C),"bad",len(bad)); [print(b) for b in bad[:4]]
