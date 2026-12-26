"""Samples of rep.py with no best Kijima fit: the profile over q by a likelihood of my own; is there an ordinary peak, and is q = 1 likelier than the fit kept?"""
import json,warnings,numpy as np; from scipy.optimize import minimize
from surpyval.recurrent import *
warnings.simplefilter("ignore")
def sample(s):
    r=np.random.default_rng([7701,s]); items=int(r.integers(1,7)); m=int(r.choice([3,8,25])); sh=r.choice([.8,1.5,2.5]); q=r.choice([0,.3,.8,1.]); x,i,c,tl=[],[],[],[]; w=r.normal(size=items)
    for k in range(items):
        n=int(r.integers(2,m+2)); t=0;v=0; ts=[]
        for _ in range(n):
            e=r.exponential()*np.exp(-.4*w[k]); g=10*((v/10)**sh+e)**(1/sh)-v; t+=g; v=q*(v+g); ts.append(t)
        x+=ts; i+=[k]*n; c+=[0]*(n-1)+[int(r.random()<.6)]; tl+=[ts[0]*.4 if s%3==0 else 0.]*n
    return np.round(x,2),np.array(i),np.array(c),np.array(tl),s%3==0
def ll(q,la,lb,D,kind):
    x,i,c,tl=D; b=np.exp(lb); H=lambda t:np.exp(b*(np.log(np.maximum(t,1e-300))-la)); s=0
    for k in np.unique(i):
        X,Cc=x[i==k],c[i==k]; v=0; p=0; t0=tl[i==k][0]
        for j,(t,cc) in enumerate(zip(X,Cc)):
            g=t-p; a=v+g; lo=v if j or not t0 else t0
            s-=H(a)-H(lo); 
            if cc==0: s+=np.log(b)-b*la+(b-1)*np.log(a)
            v=v+q*g if kind=="i" else q*(v+g); p=t
    return s
def profile(D,kind,qs):
    out=[]
    for q in qs:
        out.append(max(-minimize(lambda p:-ll(q,p[0],p[1],D,kind),[a,b],method="Nelder-Mead",options=dict(xatol=1e-6,fatol=1e-9,maxiter=600)).fun for a,b in ((2.3,0.),(2.5,.6))))
    return np.array(out)
qs=[0,.02,.1,.25,.5,.75,1,1.5,2.5,5,10,30,100,1e3,1e5]
for s,kind in ((13,"i"),(13,"ii"),(15,"ii"),(20,"i"),(3,"ii"),(12,"i"),(17,"ii"),(24,"ii"),(32,"i"),(36,"i"),(36,"ii")):
    x,i,c,tl,late=sample(s); D=(x,i,c,tl)
    with np.errstate(all="ignore"): P=profile(D,kind,qs)
    try: m=GeneralizedRenewal.fit(x,i,c,kijima=kind,**(dict(tl=tl) if late else {})); f=(m.params.round(3).tolist(),round(m.log_likelihood,4),m.maximum); mine=ll(m.params[0],np.log(m.params[1]),np.log(m.params[2]),D,kind)
    except Exception as e: f="REFUSED"; mine=None
    print(s,kind,"N",len(x),f,"mine",mine,"| profile",dict(zip(qs,P.round(3).tolist())))
