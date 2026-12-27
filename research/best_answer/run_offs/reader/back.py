"""Regressions on small samples in windows: label, height, parameters, warnings, seconds.  FIRST LAST [KIND]"""
import sys,json,time,warnings,signal,numpy as np,surpyval as sp
def _late(*a): raise TimeoutError("too long")
signal.signal(signal.SIGALRM,_late); np.seterr(all="ignore")
def data(s):
    r=np.random.default_rng([s,2400,7]); n=int(r.choice([4,5,6,8,12,30],p=[.25,.2,.2,.15,.1,.1])); p=int(r.choice([1,2],p=[.75,.25])) if n>4 else int(r.choice([1,2],p=[.85,.15]))
    Z=r.integers(0,4 if p==1 else 2,(n,p)).astype(float) if r.random()<.75 else np.round(r.normal(size=(n,p))*1.3,1)
    x=np.round(r.uniform(1,10,n),1); W=s%4; tr=np.full(n,np.inf); tl=np.zeros(n); c=np.zeros(n,int)
    if W in(0,1,3): tr=np.where(r.random(n)<.85,np.ceil(x+r.choice([.01,.5,2],n)),np.inf)
    if W in(2,3): tl=np.where(r.random(n)<.7,np.floor(x*r.uniform(.3,1,n)*.999),0.)
    if s%3==0: c=np.where((r.random(n)<.25)&np.isinf(tr),1,c); c=np.where((r.random(n)<.12)&(c==0),-1,c)
    X=np.c_[x,x]; 
    if s%5==0: q=(c==0)&(r.random(n)<.3); X[q,0]=np.maximum(np.round(x[q]*.8,1),tl[q]); c[q]=2; c=np.where(c==2,np.where(X[:,0]<X[:,1],2,0),c)
    k=dict(Z=Z,c=c,n=r.integers(1,4,n)); k["x"]=X if (c==2).any() else x
    if W!=2: k["tr"]=tr
    if W>1: k["tl"]=tl
    return k,r
L=[("WPH",sp.WeibullPH),("POLL",sp.PO(sp.LogLogistic)),("WAFT",sp.WeibullAFT),("LLAFT",sp.AFT(sp.LogLogistic)),("ExpPH",sp.ExponentialPH),("LNAFT",sp.LogNormalAFT),("GomPH",sp.PH(sp.Gompertz)),("GumPH",sp.PH(sp.Gumbel)),("LogisPO",sp.PO(sp.Logistic)),("GamAFT",sp.AFT(sp.Gamma))]
if __name__=="__main__":
  only=sys.argv[3].split(",") if len(sys.argv)>3 else None
  for s in range(int(sys.argv[1]),int(sys.argv[2])):
    k,r=data(s); pick=[L[(s//4)%4],L[int(r.integers(len(L)))]]
    for name,F in ({a:b for a,b in pick}.items() if not only else [t for t in L if t[0] in only]):
        t=time.time(); signal.alarm(120)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try: m=F.fit(**k); o=[m.maximum,-float(m.neg_ll()),[float(v) for v in m.params],m.maximum_gap]
            except Exception as e: o=[type(e).__name__+": "+str(e)[:160]]
        signal.alarm(0); print(json.dumps([s,name]+o+[[str(q.message) for q in w],round(time.time()-t,2)]),flush=True)
