# fits as they come, windows and ranges with far ends: is any that is called "proven" (or "verified") beaten by one of 40,000 members, spreads from 1e-3 to 1e21 of the ages? seeds first
import warnings,collections,numpy as np,surpyval as sp,sys,time; warnings.simplefilter("ignore")
from surpyval.univariate.parametric.fitters import _truncated_maximum as T
C=collections.Counter(); bad=[]; end=time.time()+float(sys.argv[1]); slow=[]
for s in range(int(sys.argv[2]),10**6,2):
    if time.time()>end: break
    r=np.random.default_rng([124,s]); n=int(r.integers(3,12)); nm=("Normal","Logistic","Gumbel","GumbelLEV","Weibull","LogNormal","LogLogistic")[(s//2)%7]; E=(1e6,1e10,1e18)[(s//14)%3]; free=nm in("Normal","Logistic","Gumbel","GumbelLEV")
    a=np.round(r.uniform(1,9,n),1); b=np.round(a+r.uniform(.3,4,n),1); xl,xr=a.copy(),a.copy(); k=r.random(n); g=r.choice([0,.5,1.])
    m=k<g; xl[m],xr[m]=a[m],b[m]; q=r.random(n)<.3*g; xl[q]=-np.inf if free and s%4<2 else 0.; xr[q]=a[q]; w=(r.random(n)<.4)&~q; xl[w]=a[w]; xr[w]=E
    tl=np.full(n,-np.inf if free and s%4<2 else 0.); late=r.random(n)<.3; lo=np.where(np.isfinite(xl),xl,0); tl=np.where(late&(lo>0),np.round(lo*.4,1),tl); tr=np.full(n,E) if s%3 else np.where(r.random(n)<.5,E,np.inf)
    try: d=sp.SurpyvalData(xl=xl,xr=xr,t=np.c_[tl,tr]); D=getattr(sp,nm); f=D.fit(d)
    except Exception as e: C[type(e).__name__]+=1; continue
    t=time.time(); c=f.maximum_check(); t=time.time()-t; slow.append((round(t,1),s,nm,"%g"%E)); C[f.maximum,c.status]+=1
    if c.status!="proven" and f.maximum!="verified": continue
    rows=T.truncated_rows(D,d)
    if rows is None: C["no rows"]+=1; continue
    own=T.likelihood_at(D,d,f.params); mid,sp0=T.place_and_spread(D,f.params); S=10**r.uniform(-3,21 if free else 3,40000); P=np.where(r.random(40000)<.5,mid,5. if free else 1.6)+S*r.normal(size=40000)*10**r.uniform(-2,1.5,40000)
    v=T.log_likelihood_of(T._law_behind(D),rows,P,S); j=int(np.nanargmax(v)); 
    if v[j]>own+max(1e-6,c.gap or 0)+1e-9: bad.append((s,nm,"%g"%E,f.maximum,c.status,c.gap,round(float(v[j]-own),6),"at",P[j],S[j],"fit",(mid,sp0)))
print(s,sorted(C.items(),key=str)); print("beaten",len(bad)); [print(b) for b in bad[:12]]; print("slowest checks",sorted(slow,reverse=True)[:4])
