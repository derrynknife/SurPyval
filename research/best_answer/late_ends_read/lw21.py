# a far start is a far end seen in a mirror: Normal and Logistic with themselves, Gumbel with GumbelLEV. fit, log-likelihood and label. seeds first
import warnings,sys,time,collections,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
C=collections.Counter(); end=time.time()+float(sys.argv[1]); part=int(sys.argv[2]); M={"Normal":"Normal","Logistic":"Logistic","Gumbel":"GumbelLEV","GumbelLEV":"Gumbel"}; worst=0; print(sp.__file__)
def fit(nm,x,c,t):
    try: return getattr(sp,nm).fit(x,c=c,t=t)
    except Exception as e: return type(e).__name__
for s in range(part,10**6,3):
    if time.time()>end: break
    r=np.random.default_rng([135,s]); nm=("Logistic","Normal","Logistic","Gumbel","Logistic","GumbelLEV")[(s//3)%6]; n=int(r.integers(4,12)); x=np.round(r.uniform(-9,9,n)+r.choice([0,6])*(r.random(n)<.5),1); c=r.choice([0,0,0,1,-1],n); E=float(r.choice([1e5,1e8,1e13,1e18]))
    tl=np.where(r.random(n)<.7,-E,-np.inf); tr=np.where(r.random(n)<r.choice([0,.5]),np.round(x+r.uniform(.3,6,n),1),np.inf); t=np.c_[tl,tr]
    a=fit(nm,x,c,t); b=fit(M[nm],-x,-c,np.c_[-tr,-tl]); z=fit(nm,x,c,np.c_[np.full(n,-np.inf),tr])
    if isinstance(a,str) or isinstance(b,str): C["raised, "+("alike" if a==b else "NOT alike")]+=1; continue
    da=sp.SurpyvalData(x,c=c,t=t); f=lambda p:-float(getattr(sp,nm)._neg_ll_func(da,*p,0.,0.,1.)); la,lb=f(a.params),f([-b.params[0],b.params[1]]); C["label "+("alike" if a.maximum==b.maximum else "NOT alike")]+=1; C[nm,"far start: "+a.maximum]+=1
    if a.maximum!=b.maximum or abs(la-lb)>1e-6: print(s,nm,"%g"%E,"far start:",a.maximum,la,"| mirrored far end:",b.maximum,lb,"| no start:",z if isinstance(z,str) else (z.maximum,f(z.params)),flush=True)
    if a.maximum=="verified" and not isinstance(z,str) and max(lb,f(z.params))>la+1e-6: C["FALSE VERIFIED"]+=1
print(C)
