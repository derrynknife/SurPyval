"""Copula fits: odd numbers with pairs seen only as both failed in a window late in life; even ones ordinary (truncated or not)."""
import sys,json,time,warnings,numpy as np,surpyval as sp; from surpyval.multivariate import CopulaRegression,Clayton,Frank,Gumbel,Joe,Gaussian; out=[]
F=[Clayton,Frank,Gumbel,Gaussian,Joe]; Mg=[sp.Weibull,sp.LogNormal,sp.Gompertz]
for i in range(int(sys.argv[2]),int(sys.argv[3])):
    r=np.random.default_rng([20461610,i]); f=F[i//2%5]; mg=Mg[i//2%3]; reg=i//10%2; n=int(r.integers(30,70)); g=r.gamma(1.,1.,(4*n,1)); u=(1+r.exponential(size=(4*n,2))/g)**-1.; b=[float(r.uniform(.8,2.5)) for _ in "ab"]; a=[float(r.uniform(3,9)) for _ in "ab"]; x=np.c_[a[0]*(-np.log(u[:,0]))**(1/b[0]),a[1]*(-np.log(u[:,1]))**(1/b[1])]; x=np.maximum(x,.01)
    en=np.where(r.random((4*n,2))<.35,r.uniform(0,2.5,(4*n,2)),0.); ok=(x>en).all(1); x,en=x[ok][:n],en[ok][:n]; n=len(x); cz=r.uniform(4,20,(n,2)); cz=np.maximum(cz,en+.1); c=(x>cz).astype(int); x=np.minimum(x,cz); tl=en.copy(); tr=np.full((n,2),np.inf); xl=x.copy(); xr=x.copy(); iv=(c==0)&(r.random((n,2))<.25); xl[iv]=np.maximum(np.floor(x[iv]),en[iv]); xr[iv]=np.floor(x[iv])+1; c[iv]=2
    if i%2:
        k=int(r.integers(2,8)); L=float(r.choice([25,40,70])); w=float(r.choice([.5,5])); p=L+w*r.random((k,2)); x=np.r_[x,p]; xl=np.r_[xl,p]; xr=np.r_[xr,p]; c=np.r_[c,np.zeros((k,2),int)]; tl=np.r_[tl,np.full((k,2),L)]; tr=np.r_[tr,np.full((k,2),L+w)]
    kw=dict(xl=xl,xr=xr) if (c==2).any() else {}; t=np.stack([np.where(tl>0,tl,0.),tr],axis=2); Z=r.integers(0,2,len(x)).astype(float)[:,None]; how=["MLE","IFM"][i//4%2]; t0=time.time()
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try: m=CopulaRegression.fit(x,Z=[Z,Z],c=c,t=t,**kw,copula=f,margins=[sp.PH(mg)]*2,how=how) if reg else f.fit(x,c=c,t=t,**kw,margins=[mg,mg],how=how); rec=[getattr(m,"maximum",None),float(m.neg_ll()),[np.ravel(getattr(m,"params",[])).tolist(),*[np.ravel(q.params).tolist() for q in m.margins]]]
        except Exception as e: rec=[type(e).__name__,None,str(e)[:200]]
    out.append([i,f.name+" "+mg.name+(" reg" if reg else "")+" "+how+(" late" if i%2 else ""),*rec,[str(v.message)[:110] for v in W],time.time()-t0]); json.dump(out,open(sys.argv[1],"w"))
