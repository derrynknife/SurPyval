"""Exponential/Rayleigh regressions on samples in windows: the fit, and the best of many climbs in my own likelihood.
Every claim judged: "verified" (nothing higher, one peak), has_a_best, heights below.  FIRST LAST OUT"""
import sys,json,time,warnings,signal,numpy as np,surpyval as sp; from scipy.optimize import minimize
np.seterr(all="ignore")
def _late(*a): raise TimeoutError("too long")
signal.signal(signal.SIGALRM,_late)
def data(s):
    r=np.random.default_rng([s,2421]); n=int(r.choice([3,4,6,10,25,80],p=[.15,.2,.2,.2,.15,.1])); p=int(r.choice([1,2,3],p=[.6,.25,.15])); p=min(p,max(1,n-2))
    Z=r.integers(0,3,(n,p)).astype(float) if r.random()<.4 else np.round(r.normal(size=(n,p))*r.choice([1,3]),2)
    lam=np.exp(np.clip(Z@r.normal(size=p)*r.choice([.5,2]),-6,6)); x=np.maximum(np.round(r.exponential(1/lam)*5,3),.001); W=s%4; c=np.zeros(n,int); tr=np.full(n,np.inf); tl=np.zeros(n)
    if W!=2: tr=np.where(r.random(n)<r.choice([1,.8,.5]),np.round(x*(1+10**r.uniform(-1.5,2,n)),3)+.001,np.inf)
    if W>=2: tl=np.where(r.random(n)<.6,np.round(x*r.uniform(0,.95,n),4),0.)
    if s%3==0: c=np.where((r.random(n)<.3)&np.isinf(tr),1,c); c=np.where((r.random(n)<.12)&(c==0),-1,c)
    X=np.c_[x,x]
    if s%5==0: q=(c==0)&(r.random(n)<.35); X[q,0]=np.maximum(np.round(x[q]*.7,3),tl[q]); c[q]=2; c=np.where((c==2)&(X[:,0]>=X[:,1]),0,c)
    k=dict(Z=Z,c=c,n=r.integers(1,5,n)); k["x"]=X if (c==2).any() else x
    if W!=2: k["tr"]=tr
    if W>1: k["tl"]=tl
    return k
def own(k,beta):
    X=np.asarray(k["x"],float); X=X if X.ndim==2 else np.c_[X,X]; n=k["n"].astype(float); c=k["c"]; m=len(n); l=k.get("tl",np.zeros(m))**beta; r=k.get("tr",np.full(m,np.inf))**beta
    a=np.where(c==-1,l,X[:,0]**beta); b=np.where(c==1,r,X[:,1]**beta); A,B,C=a-l,b-a,r-l; ex=c==0; D=np.c_[np.ones(m),k["Z"]]; d0=float(np.sum(n[ex]*np.log(beta*X[ex,0]**(beta-1))))
    def g(w): return np.where(w<1e-8,np.log(np.maximum(w,1e-300))-w/2,np.log(-np.expm1(-w)))
    def f1(w): return np.where(w<1e-8,1-w/2,np.where(w>600,0,w/np.expm1(np.minimum(w,600))))
    def nll(u):
        s=D@u; t=np.exp(np.clip(s,-700,600)); v=np.where(ex,s,np.where(np.isfinite(B),g(t*np.where(np.isfinite(B),B,1)),0))-t*A-np.where(np.isfinite(C),g(t*np.where(np.isfinite(C),C,1)),0)
        q=np.where(ex,1,np.where(np.isfinite(B),f1(t*np.where(np.isfinite(B),B,1)),0))-t*A-np.where(np.isfinite(C),f1(t*np.where(np.isfinite(C),C,1)),0)
        o=-float(n@v)-d0; return (o,-(n*q)@D) if np.isfinite(o) else (1e10,np.zeros(len(u)))
    return nll,D.shape[1],D
E_={"ExpPH":(sp.ExponentialPH,1),"RayPH":(sp.PH(sp.Rayleigh),2),"ExpAFT":(sp.AFT(sp.Exponential),1),"RayAFT":(sp.AFT(sp.Rayleigh),2)}
def coords(name,p):
    p=np.array(p,float); return np.r_[np.log(p[0]),p[1:]] if name[:3]=="Exp" else np.r_[-np.log(2)-2*np.log(p[0]),p[1:]*(2 if name=="RayAFT" else 1)]
if __name__=="__main__":
  out=open(sys.argv[3],"w"); brute=len(sys.argv)>4
  for s in range(int(sys.argv[1]),int(sys.argv[2])):
    k=data(s); name=list(E_)[(0,0,1,2,3)[(s//4)%5]]; F,beta=E_[name]; signal.alarm(90); t=time.time(); rec=dict(s=s,m=name)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=F.fit(**k); rec.update(lab=m.maximum,ll=-float(m.neg_ll()),p=[float(v) for v in m.params],gap=m.maximum_gap,oth=[float(o.below) for o in m.other_peaks],w=[str(q.message)[:200] for q in w])
        except Exception as e: rec.update(lab=type(e).__name__,msg=str(e)[:120])
    signal.alarm(0); rec["t"]=round(time.time()-t,3)
    if brute:
        f,d,D=own(k,beta); r=np.random.default_rng([s,5]); st=[r.normal(size=d)*r.choice([1,4,12])+np.r_[-np.log(np.median(k["x"])),np.zeros(d-1)] for _ in range(50)]
        if "p" in rec and np.all(np.isfinite(rec["p"])): u=coords(name,rec["p"]); rec["own"]=-f(u)[0]; st.append(u)
        R=[]
        for v in st:
            q=minimize(f,v,jac=True,method="BFGS",options=dict(gtol=1e-9,maxiter=500)); R.append((q.fun,q.x))
        R.sort(key=lambda q:q[0]); rec["best"]=-float(R[0][0]); rec["bestat"]=R[0][1].tolist(); rec["far"]=float(np.max(np.abs(D@R[0][1])))
    out.write(json.dumps(rec)+"\n"); out.flush()
