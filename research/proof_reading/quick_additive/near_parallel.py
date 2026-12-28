"""Near-parallel limits, few units, tiny and huge levels: quick beside barriers in one tree. SECONDS PART"""
import sys,time,warnings,collections,numpy as np,surpyval as sp
from surpyval.univariate.regression.additive_hazards._linear_region import LinearRegion as L
T0,S0=L._touching,L.settle; secs,part=float(sys.argv[1]),int(sys.argv[2]); C=collections.Counter(); bad=[]; tm=[0,0]; used=[0,0]
def T1(self,*a):
    v=T0(self,*a); used[v is None]+=1; return v
F=[sp.ExponentialAH,sp.WeibullAH,sp.AH(sp.Rayleigh),sp.AH(sp.Gompertz)]; end=time.time()+secs; k=0
def run(q,f):
    L._touching,L.settle=(T1,S0) if q else (lambda *a:None,lambda s,quick=False:S0(s)); t=time.time()
    with warnings.catch_warnings(record=True) as Q:
        warnings.simplefilter("always")
        try: v=np.ravel(np.asarray(f(),float))
        except Exception as e: v=type(e).__name__+str(e)[:60]
    tm[q]+=time.time()-t; return v,sorted({str(w.message)[:60] for w in Q})
while time.time()<end:
    k+=1; r=np.random.default_rng([20261228,2527,part,k]); n=int(r.integers(6,40)); p=int(r.integers(1,4)); B=r.uniform(0,2,(max(2,n//4),p)); Z=B[r.integers(len(B),size=n)]*(1+r.choice([0,1e-3,1e-6,1e-9,1e-12])*r.normal(size=(n,p)))
    if p>1 and r.random()<.3: Z[:,1]=Z[:,0]*(1+1e-3*r.normal(size=n))
    if r.random()<.3: Z=Z-r.uniform(0,2,p)
    x=10*r.weibull(1.5,n); 
    if r.random()<.4: x=np.maximum(np.round(x),1)
    e=np.quantile(x,r.choice([.6,1])); c=(x>e)*1; x=np.minimum(x,e); m=F[k%4]; a=float(r.choice([.99,.5,.05,1e-4,1e-8])); z=Z[:1] if r.random()<.6 else np.abs(r.normal(size=(1,p)))
    kw=dict(Z=Z,c=c)
    try:
        with warnings.catch_warnings(): warnings.simplefilter("ignore"); M=m.fit(x,**kw); 
    except Exception as E: C[type(E).__name__]+=1; continue
    g=lambda:m.fit(x,**kw); t=float(np.median(x))
    A=dict(mean=lambda M:M.mean_cb(z,alpha_ci=a,method="lr"),df=lambda M:M.cb(t,z,on="df",alpha_ci=a,method="lr"),sf=lambda M:M.cb([t,3*t],z,on="sf",alpha_ci=a,method="lr"),co=lambda M:M.param_cb("coef_0",alpha_ci=a,method="lr"),p0=lambda M:M.param_cb(M.parameter_names[0],alpha_ci=a,method="lr"))
    with warnings.catch_warnings(): warnings.simplefilter("ignore"); M2=g()
    for q,f in A.items():
        u,v=run(0,lambda:f(M2)),run(1,lambda:f(M)); C["n"]+=1
        if isinstance(u[0],str) or isinstance(v[0],str): ok=isinstance(u[0],str) and isinstance(v[0],str) and u[0]==v[0]; d=0 if ok else 9
        else:
            w=np.ptp(u[0].reshape(-1,2),axis=1).repeat(2); w=np.where(np.isfinite(w)&(w>0),w,np.maximum(np.abs(u[0]),1e-300))
            with np.errstate(all="ignore"): dd=np.where((u[0]==v[0])|(np.isnan(u[0])&np.isnan(v[0])),0,np.abs(u[0]-v[0])/w); d=np.max(np.where(np.isnan(dd),9,dd))
        C["<1e-7" if d<1e-7 else "<1e-5" if d<1e-5 else "MORE"]+=1
        if d>=1e-5: bad.append((k,m.name if hasattr(m,"name") else "",n,p,a,q,"barrier",u[0],"quick",v[0],u[1],v[1],"at",M.params.round(5).tolist()))
        if u[1]!=v[1]: C["W"]+=1; bad.append(("W",k,q,a,u,v))
print(k,dict(C),"seconds barrier, quick",np.round(tm,1),"touching taken, not",used); [print(str(b)[:520]) for b in bad[:14]]
