# MPS without an offset (and Exponential/Rayleigh with one): proof v separate search on the package's own measure
import mpmath as mp
mp.mp.dps=60
import sys,time,numpy as np, surpyval as sp
from collections import Counter
from scipy.optimize import minimize
from surpyval.univariate.parametric.fitters import spacings_proof as s
np.seterr(all="ignore"); import warnings; warnings.simplefilter("ignore")
rng=np.random.default_rng(int(sys.argv[1])); t0=time.time(); C=Counter(); J=Counter(); bad=[]; i=0; diff=0
def exact(nm,off,p,x,c,n):
    p=[mp.mpf(float(v)) for v in p]; g=p.pop(0) if off else mp.mpf(0)
    G={"N":(mp.ncdf,lambda z:mp.ncdf(-z),mp.npdf),"L":(lambda z:1/(1+mp.exp(-z)),lambda z:1/(1+mp.exp(z)),lambda z:mp.exp(-z)/(1+mp.exp(-z))**2),
       "S":(lambda z:-mp.expm1(-mp.exp(z)),lambda z:mp.exp(-mp.exp(z)),lambda z:mp.exp(z-mp.exp(z))),"B":(lambda z:mp.exp(-mp.exp(-z)),lambda z:-mp.expm1(-mp.exp(-z)),lambda z:mp.exp(-z-mp.exp(-z)))}
    a=p[0]; b=p[1] if len(p)>1 else None
    law,z,dz={"Weibull":("S",lambda v:b*mp.log(v/a),lambda v:b/v),"LogLogistic":("L",lambda v:b*mp.log(v/a),lambda v:b/v),"LogNormal":("N",lambda v:(mp.log(v)-a)/b,lambda v:1/(b*v)),
      "Normal":("N",lambda v:(v-a)/b,lambda v:1/b),"Logistic":("L",lambda v:(v-a)/b,lambda v:1/b),"Gumbel":("S",lambda v:(v-a)/b,lambda v:1/b),"GumbelLEV":("B",lambda v:(v-a)/b,lambda v:1/b),
      "BirnbaumSaunders":("N",lambda v:(mp.sqrt(v/b)-mp.sqrt(b/v))/a,lambda v:(mp.sqrt(v/b)+mp.sqrt(b/v))/(2*a*v)),
      "Exponential":("S",lambda v:mp.log(a*v),lambda v:1/v),"Rayleigh":("S",lambda v:mp.log(v*v/(2*a*a)),lambda v:2/v)}[nm]
    F,Q,f=G[law]; X=[mp.mpf(float(v))-g for v in x]; t=mp.mpf(0); E=[v for v,k in zip(X,c) if k==0]
    if E[0]<=0: return mp.mpf("-inf")
    t+=mp.log(F(z(E[0])))+mp.log(Q(z(E[-1])))
    for u,v in zip(E,E[1:]): t+=mp.log(F(z(v))-F(z(u))) if z(v)<0 else mp.log(Q(z(u))-Q(z(v)))
    for v,k,w in zip(X,c,n):
        w=int(w)
        if k==0 and w>1: t+=(w-1)*mp.log(f(z(v))*dz(v))
        if k==1 and v>0: t+=w*mp.log(Q(z(v)))
        if k==-1: t+=w*mp.log(F(z(v))) if v>0 else mp.mpf("-inf")
    return t
B=[("Weibull",0),("LogNormal",0),("LogLogistic",0),("Normal",0),("Logistic",0),("Gumbel",0),("GumbelLEV",0),("BirnbaumSaunders",0),("Exponential",1),("Rayleigh",1),("Uniform",0),("Exponential",0),("Rayleigh",0)]
while time.time()-t0<48:
    nm,off=B[i%13]; i+=1; d=getattr(sp,nm); k=int(rng.integers(1,8)); sc=rng.choice([1e-8,1,1e8])
    x=np.unique(np.round(np.exp(rng.normal(0,rng.choice([.01,1,3]),k)),4)); k=len(x)
    c=np.zeros(k,int) if rng.random()<.5 or nm=="Uniform" else rng.choice([-1,0,1],k,p=[.2,.6,.2]); n=np.where(rng.random(k)<.3,rng.choice([2,50,10**6],k),1).astype(int)
    if not (c==0).any(): continue
    rows=s.spacings_of(x*sc,c,n); ex=s.best_exists(d,rows,bool(off))[0]
    m=(lambda v:-float(d.neg_mean_D(x-v[0],c,n,-np.inf,np.inf,*v[1:])*1.)) if off else (lambda v:-float(d.neg_mean_D(x,c,n,-np.inf,np.inf,*v)))
    norm=n.sum()+(c==0).any()
    # positive parameters on the log scale
    pos={"Weibull":[1,1],"LogNormal":[0,1],"LogLogistic":[1,1],"BirnbaumSaunders":[1,1],"Exponential":[1],"Rayleigh":[1]}.get(nm,[0,1]); 
    if nm=="Uniform": pos=[0,0]
    if off: pos=[0]+pos
    g=lambda t:[np.exp(a) if q else a for a,q in zip(t,pos)]
    def f(t):
        v=-m(g(t)); return v if np.isfinite(v) else 1e300
    st=[]
    med,wd=np.median(x),np.std(x)+.05*np.median(x)
    lm,lw=np.median(np.log(x)),np.std(np.log(x))+.05
    base={"Weibull":[lm,-np.log(lw)],"LogLogistic":[lm,-np.log(lw)],"LogNormal":[lm,lw and np.log(lw)],"BirnbaumSaunders":[np.log(lw),lm],"Exponential":[-lm],"Rayleigh":[lm],"Uniform":[x[0]-wd,x[-1]+wd]}.get(nm,[med,np.log(wd)])
    if off: base=[min(x[c<1])-wd]+[(-np.log(wd) if nm=="Exponential" else np.log(wd))]
    best=(1e300,None)
    for h in (0,.7,1.5):
        r=minimize(f,np.array(base)+rng.normal(size=len(base))*h*(wd if nm=="Uniform" else 1),method="Nelder-Mead",options=dict(xatol=1e-9,fatol=1e-14,maxiter=700,maxfev=700))
        if r.fun<best[0]: best=(r.fun,r.x)
    if best[1] is None: C[(nm,off,"no search")]+=1; continue
    rows1=s.spacings_of(x,c,n)
    p0=np.array(g(best[1]+rng.normal(size=len(base))*rng.choice([0,1e-5,1e-3,.05])*(wd if nm=="Uniform" else 1)))
    pr=s.prove_best(d,rows1,p0,bool(off)); C[(nm,off,ex,pr is not None and pr[0].holds)]+=1
    if pr and pr[0].holds:
        if ex is False: bad.append(("proven though none",nm,x.tolist(),c.tolist(),n.tolist()))
        at=m(pr[1])*norm; hi=-best[0]*norm
        mm=float(np.median(x)); big=n.max()>1000
        if nm!="Uniform" and (hi>at+pr[0].short_by+1e-9*(1+abs(hi)) or rng.random()<.15):
            C[(nm,"mp checked",True,True)]+=1; J["mp"]+=1
            E0=exact(nm,off,pr[1],x,c,n); E1=exact(nm,off,g(best[1]),x,c,n); top=E1
            for _ in range(12):
                q=[a*(1+h) if ps else a+h*(abs(pr[1][-1]) if not off else wd) for a,h,ps in zip(pr[1],rng.normal(size=len(pr[1]))*10**rng.uniform(-9,-1),pos)]
                top=max(top,exact(nm,off,q,x,c,n))
            if top>E0+mp.mpf(pr[0].short_by): J["mp beaten"]+=1; bad.append(("EXACT",nm,off,x.tolist(),c.tolist(),n.tolist(),float(top-E0),pr[0].short_by,float(E0)))
        elif hi>at+pr[0].short_by+1e-9*(1+abs(hi)): bad.append(("beaten",nm,off,x.tolist(),c.tolist(),n.tolist(),hi-at,pr[0].short_by))
        if not pr[0].moved and m(p0)*norm<hi-1e-5-1e-10*abs(hi): bad.append(("off kept",nm,hi-m(p0)*norm))
print(sys.argv[1],i,"bad",len(bad)); [print(b) for b in bad[:4]]; print(dict(J)); 0 and print({k:v for k,v in C.items() if k[2:]!=(True,True)})
