"""Gompertz regressions on small and awkward samples, chosen before the branch
was read: one line a fit. `python sweep.py PART OF`; seeds 0..399 fixed."""
import json,sys,time,warnings,signal,numpy as np,surpyval as sp
part,of=int(sys.argv[1]),int(sys.argv[2])
# (a file of lines already done, to go on after a stop)
DONE={json.loads(v)[0] for v in open(sys.argv[3]) if v.endswith("]\n")} if len(sys.argv)>3 else set()
F={"PH":sp.PH(sp.Gompertz),"AFT":sp.AFT(sp.Gompertz),"PO":sp.PO(sp.Gompertz),"AH":sp.AH(sp.Gompertz)}
class Late(Exception): pass
def ring(*a): raise Late()
signal.signal(signal.SIGALRM,ring)
def case(s):
    r=np.random.default_rng([62,s]); n=int(r.choice([4,5,7,10,16,30,80])); p=int(r.choice([1,1,2,3]))
    Z=r.normal(size=(n,p)) if s%3 else r.integers(0,2,(n,p)).astype(float); b=r.normal(0,.7,p)
    a=float(r.choice([.02,.2,1.,-.05])); e=r.exponential(size=n)*np.exp(-Z@b); u=e*a/.05; x=np.where(1+u>0,np.log1p(np.maximum(u,-.999))/a,30.)+.01
    x=np.round(x*float(r.choice([1,1e-3,1e3])),6)+1e-6; kind=("plain","running","late","windows","ranges","mixed")[s%6]
    c=np.zeros(n,int); X=np.column_stack([x,x]); kw={}
    if kind in("running","late","mixed"): c[r.random(n)<.35]=1
    if kind in("ranges","mixed"):
        k=(r.random(n)<.5)&(c==0); w=np.median(x); X[k,0]=np.floor(x[k]/w)*w; X[k,1]=X[k,0]+w; c[k]=2; z=k&(X[:,0]==0); c[z]=-1; X[z,0]=X[z,1]
    if kind in("late","windows","mixed"): kw["tl"]=np.where((r.random(n)<.7)&(c!=-1),X[:,0]*r.uniform(0,.99,n),0.)
    if kind in("windows","mixed"): kw["tr"]=np.where((r.random(n)<.6)&(c!=1),X[:,1]*r.uniform(1.01,2,n),np.inf)
    m=s%7
    if m==1: Z=Z*300.
    if m==2: Z=Z+300.
    if m==3: Z=300.+.5*Z
    if m==4: Z=np.round(Z)*1e4
    if m==5: kw["fixed"]={"shape":float(r.choice([.1,.01,-.05,1.]))}
    if m==6: kw["fixed"]={"beta_0":float(r.choice([0,.3,-1.]))}
    return X,Z,c,kw,f"{kind} n={n} p={p} m={m}"
if __name__=="__main__":
    for s in range(400):
        if s%of!=part: continue
        X,Z,c,kw,tag=case(s)
        for name,f in F.items():
            k2=dict(kw)
            if "beta_0" in k2.get("fixed",{}):
                k2["fixed"]={"coef_0":k2["fixed"]["beta_0"]}
            if f"{s} {name} {tag}" in DONE: continue
            t=time.time(); signal.alarm(120)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                try: m=f.fit(X,Z=Z,c=c,**k2); out=[m.maximum,float(m.neg_ll()),[float(v) for v in m.params],[round(o.below,6) for o in (getattr(m,"other_peaks",None) or [])]]
                except Late: out=["LATE",None,None,None]
                except Exception as e: out=["!"+type(e).__name__,None,str(e)[:300],None]
                finally: signal.alarm(0)
            print(json.dumps([f"{s} {name} {tag}",*out,sorted(a.category.__name__+": "+str(a.message)[:400] for a in w),round(time.time()-t,2)]),flush=True)
