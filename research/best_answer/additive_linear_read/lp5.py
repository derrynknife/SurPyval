# Theorem A16: groups in windows. own criterion and own best hazard of each group beside the fit. seeds first
import warnings; warnings.simplefilter("ignore")
import sys,time,numpy as np,surpyval as sp,collections
from scipy.optimize import minimize_scalar
C=collections.Counter(); bad=[]; end=time.time()+float(sys.argv[2])
for s in range(int(sys.argv[1]),10**6,2):
    if time.time()>end: break
    r=np.random.default_rng([116,s]); G=int(r.integers(1,4)); n=int(r.integers(G+1,12)); g=np.r_[np.arange(G),r.integers(0,G,n-G)]
    V=np.vstack([np.zeros((1,max(G-1,1))),np.eye(max(G-1,1))[:G-1]*r.choice([1,-2,.5])+ (r.integers(0,2)*np.triu(np.ones((G-1,G-1)),1) if G>1 else 0)]) if G>1 else np.zeros((1,1))
    e=np.round(np.where(r.random(n)<.5,r.uniform(0,3,n),0),1); f=np.where(r.random(n)<r.choice([1,.6]),np.round(e+r.uniform(3,12,n),1),np.inf); D=np.where(np.isfinite(f),f-e,8.)
    x=np.round(e+D*r.beta(1,r.choice([1,1.5,3]),n)*.95+.05,1); c=r.choice([0,0,0,0,1,-1,2],n); y=np.minimum(np.round(x+.1+D*.2,1),f); w=r.integers(1,4,n) if s%3==0 else np.ones(n,int)
    k=(x<=e)|(x>=f); x[k]=e[k]+D[k]*.5
    a=np.where(c==-1,e,x); b=np.where(c==0,a,np.where(c==1,f,np.where(c==-1,x,y))); says=(a>e)|(b<f)|(c==0)
    if G==1: continue
    R=[];ok=True
    def term(h,o):
        t=0
        for i in np.flatnonzero(o):
            t+=w[i]*(np.log(h) if c[i]==0 else np.log(-np.expm1(-h*(b[i]-a[i]))) if np.isfinite(b[i]) else 0.)-w[i]*h*(a[i]-e[i])-(w[i]*np.log(-np.expm1(-h*(f[i]-e[i]))) if np.isfinite(f[i]) else 0)
        return t
    for j in range(G):
        o=says&(g==j)
        A=np.any(a[o]>e[o]); inf=~np.isfinite(f[o]); M=sum(w[i]*((e[i]+f[i]-a[i]-b[i])/2 if np.isfinite(f[i]) else e[i]-a[i]) for i in np.flatnonzero(o)); B=np.any(inf&(c[o]!=1)) or M>1e-9
        if not(A and B): ok=False; break
        R.append(np.exp(minimize_scalar(lambda q:-term(np.exp(q),o),bounds=(-20,12),method="bounded",options=dict(xatol=1e-10)).x))
    X=[[p,q] if cc==2 else p for p,q,cc in zip(x,y,c)] if (c==2).any() else x
    try: m=sp.ExponentialAH.fit(X,Z=V[g],c=c,n=w,t=np.c_[np.where(e>0,e,-np.inf),f]) 
    except Exception as ex: C["criterion",ok,type(ex).__name__,str(ex)[:60]]+=1; continue
    if not np.isfinite(f).any(): continue
    th=m.maximum_check().exists_theorem or ""; C["criterion",ok,m.maximum,th[-4:]]+=1
    if ok:
        h=m.params[0]+V@np.nan_to_num(m.params[1:]); d=np.abs(h/np.array(R)-1).max(); C["hazards agree" if d<1e-3 else "hazards DIFFER",m.maximum]+=1
        if d>=1e-3 and m.maximum=="verified": bad.append((s,h,R))
    if ("A16" in th)!=(ok and m.maximum=="verified"): bad.append((s,ok,m.maximum,th))
for k,v in sorted(C.items(),key=str): print(v,k)
print(len(bad),bad[:6])
