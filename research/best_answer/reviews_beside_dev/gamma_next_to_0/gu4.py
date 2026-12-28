"""Regressions with a Gamma life: ordinary data in hex, and extreme data with the log-likelihood against 40 digits."""
import sys,json,time,warnings,numpy as np,mpmath as mp,surpyval as sp; sys.path.insert(0,"rest"); from gu3 import lf; warnings.simplefilter("ignore")
F=dict(AFT=sp.AFT(sp.Gamma),PH=sp.PH(sp.Gamma),PO=sp.PO(sp.Gamma),AH=sp.AH(sp.Gamma))
def LLr(name,p,X,c,n,Z,tl):
    a,b=mp.mpf(p[0]),mp.mpf(p[1]); B=[mp.mpf(q) for q in p[2:]]; s=mp.mpf(0)
    for (l,h),q,m,z,t in zip(X,c,n,Z,tl):
        e=sum(u*mp.mpf(v) for u,v in zip(B,z)); ph=mp.exp(e)
        H=(lambda x:-mp.log(1-lf(a,b*ph,x)) if name=="AFT" else -ph*mp.log(1-lf(a,b,x))) 
        lh=lambda x:(lambda r:a*mp.log(r)-mp.loggamma(a)+(a-1)*mp.log(mp.mpf(x))-r*mp.mpf(x)-mp.log(1-lf(a,r,x)))(b*ph if name=="AFT" else b)+(0 if name=="AFT" else e)
        s+=m*((lh(l)-H(l)) if q==0 else -H(l) if q==1 else mp.log(1-mp.exp(-H(h))) if q==-1 else mp.log(mp.exp(-H(l))-mp.exp(-H(h))))+m*(H(t) if t>0 else 0)
    return float(s)
for i in range(60):
    r=np.random.default_rng([281228,23,i]); ext=i>=24; m=25; Z=r.normal(size=(m,1+i%2)); k=10**r.uniform(-2.3,-1.7) if ext else 10**r.uniform(-.3,1); 
    x=10.**np.clip(-r.exponential(1/k/2.3,m)+r.uniform(0,120),-300,300) if ext else r.gamma(k,1/k,m); 
    if ext and i%3==0: Z=Z*20
    c=(r.uniform(size=m)<.3)*1; u=r.uniform(size=m); c[u>.85]=-1; X=np.c_[x,x]; 
    if i%4==0: c[u<.15]=2; X[c==2,1]*=3
    tl=np.where(c==-1,0,x*r.uniform(0,.8,m)) if i%5==0 else np.zeros(m); n=np.ones(m)
    for nm,f in F.items():
        if ext and nm=="AH": continue
        t=time.time()
        try: q=f.fit(X if (c==2).any() else x,Z=Z,c=c,**(dict(tl=tl) if i%5==0 else {}))
        except Exception as e: print(json.dumps(dict(i=i,nm=nm,err=type(e).__name__+str(e)[:90]))); continue
        R=dict(i=i,nm=nm,ext=ext,p=[float(v).hex() for v in q.params],ll=-float(q.neg_ll()),mx=q.maximum,t=round(time.time()-t,2))
        if ext and nm in("AFT","PH"):
            try: R["true"]=LLr(nm,q.params.tolist(),X,c,n,Z,tl)
            except Exception as e: R["true"]=None
            b=q.params; R["near0"]=bool((b[1]*x*(np.exp(Z@b[2:]) if nm=="AFT" else 1)<2.3e-308).any())
        print(json.dumps(R),flush=True)
