# seed 90777: where a theorem leaves one peak, do other starts find another?
import warnings,collections,sys; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
import scipy.stats as st
from scipy.optimize import minimize
from surpyval.univariate.regression import _optima as o
was=o.is_read; o.is_read=lambda t: True if "Corollary 13" in t else was(t)
rng=np.random.default_rng(90777); C=collections.Counter(); inf=np.inf
F={"WeibullPH":sp.WeibullPH,"WeibullAFT":sp.WeibullAFT,"LogNormalAFT":sp.LogNormalAFT,"LogisticPO":sp.LogisticPO,"ExponentialPH":sp.ExponentialPH,"Gompertz":sp.PH(sp.Gompertz),"LogLogisticPO":getattr(sp,"LogLogisticPO",None)}
F={k:v for k,v in F.items() if v is not None}
for k in range(280):
    nm=list(F)[k%len(F)]; m=int(rng.integers(6,14)); q=int(rng.integers(1,3))
    Z=rng.integers(0,3,(m,q)).astype(float); 
    if rng.random()<.15 and q==2: Z[:,1]=2*Z[:,0]+1
    a=np.sort(rng.uniform(1,20,(m,2)),axis=1); kind=rng.integers(4)
    c=np.zeros(m,int) if kind==0 else rng.choice([0,1],m,p=[.6,.4]) if kind==1 else rng.choice([-1,0,1,2],m) if kind==2 else rng.choice([0,1],m)
    x=np.where((c==2)[:,None],a,a[:,[0]]); kw={}
    if rng.random()<.5: kw["tl"]=np.where(rng.random(m)<.5,a[:,0]*rng.uniform(.1,.9,m),0)
    if rng.random()<.25: kw["tr"]=np.where(rng.random(m)<.5,a[:,1]+3,inf)
    try: f=F[nm].fit(x if (c==2).any() else x[:,0],Z,c=c,**kw)
    except Exception as e: C[nm,"refused"]+=1; continue
    t=o.one_at_most(f); s=f.solution
    try: str(s); s.count_optima(); s.compare(5.,Z=Z[0]) if f.maximum!="no finite maximum" else 0
    except Exception as e: print("ERR",k,nm,type(e).__name__,str(e)[:200])
    C[nm,t.split(": ")[-1] or "-",f.maximum]+=1
    if t and f.maximum!="no finite maximum" and not f.aliased.size:
        law={"WeibullPH":"c","WeibullAFT":"c","ExponentialPH":"c","LogNormalAFT":"p","LogisticPO":"l"}.get(nm)
        if law is None: C["gompertz left out"]+=1; continue
        y=(lambda v:v) if nm=="LogisticPO" else np.log
        lo=np.where(c==-1,-inf,y(x[:,0])); hi=np.where(c==1,inf,y(x[:,1])); tl=kw.get("tl",np.zeros(m)); l=np.where(tl>0,y(np.where(tl>0,tl,1)),-inf); r=y(kw["tr"]) if "tr" in kw else np.full(m,inf)
        lo=np.maximum(lo,l); hi=np.minimum(hi,r)
        lsf={"c":lambda z:-np.exp(np.minimum(z,600)),"p":st.norm.logsf,"l":st.logistic.logsf}[law]
        lpdf={"c":lambda z:z-np.exp(np.minimum(z,600)),"p":st.norm.logpdf,"l":st.logistic.logpdf}[law]
        def nll(u):
            b=1.0 if nm=="ExponentialPH" else np.exp(np.clip(u[-1],-30,30)); mu=Z@u[1:1+q]+u[0]
            with np.errstate(all="ignore"):
                P=lambda A,B:lsf(mu+b*A)+np.log(-np.expm1(np.where(np.isinf(B),-inf,lsf(mu+b*np.where(np.isinf(B),0,B)))-lsf(mu+b*A)))
                A0=np.where(np.isinf(lo),-1e3/b*0-1e6,lo); L0=np.where(np.isinf(l),-1e6,l)
                v=np.where(c==0,lpdf(mu+b*np.where(c==0,x_y,0))+np.log(b),P(A0,hi))-P(L0,r)
            v=-v.sum(); return v if np.isfinite(v) else 1e10
        x_y=y(x[:,0]); best=[]
        for _ in range(8):
            u=np.r_[-rng.uniform(0,6),rng.normal(size=q)*1.5,rng.normal()*.8]
            r_=minimize(nll,u,method="Nelder-Mead",options=dict(xatol=1e-9,fatol=1e-12,maxiter=8000,maxfev=8000)); r_=minimize(nll,r_.x,method="Nelder-Mead",options=dict(xatol=1e-9,fatol=1e-12,maxiter=8000,maxfev=8000)); best.append(r_.fun)
        best=np.array(best)+(0 if nm=="LogisticPO" else x_y[c==0].sum()); base=f.neg_ll()
        C["checked",nm,t.split(": ")[-1]]+=1
        if best.min()<base-1e-5: print("LOWER",k,nm,t,base,best.min(),f.maximum)
        if np.sum(best>base+1e-3): print("other end",k,nm,t,(best-base).round(4))
for x in sorted(C.items(),key=str): print(x)
