import numpy as np
from surpyval.utils.covering_laws import LAWS
def data(r,law,p=1,N=None,mode=None,levels=None):
    """rows on [0,1]: exact, running, found by, ranges; windows late, ending, both, none."""
    N=N or int(r.integers(2,9)); X=np.ones((N,1+p))
    if p: X[:,1:]=(r.integers(0,3,(N,p))/2. if levels is None else np.asarray(levels)[r.integers(0,len(levels),(N,p))])
    l=np.where(r.random(N)<.6,r.uniform(0,.45,N),-np.inf); R=np.where(r.random(N)<.4,r.uniform(.6,1,N),np.inf)
    a=np.where(np.isfinite(l),l,0); b=np.where(np.isfinite(R),R,1.); s=a+(b-a)*r.uniform(.05,.95,N); e=s.copy(); k=r.random(N)
    run=(k<.25); e[run]=R[run]; left=(k>.25)&(k<.4); e[left]=s[left]; s=np.where(left,l,s); rg=(k>.4)&(k<.55); e=np.where(rg,np.where(np.isfinite(s),s,0)+(b-np.where(np.isfinite(s),s,0))*r.uniform(.1,.9,N),e)
    says=~((s==l)&(e==R)); 
    return tuple(v[says] for v in (X,l,s,e,R,r.integers(1,4,N).astype(float)))
def exact_ll(law,D,k,b,mp):
    X,l,s,e,R,n=D; out=mp.mpf(0)
    def F(z): return {"logit":lambda z:1/(1+mp.exp(-z)),"cloglog":lambda z:-mp.expm1(-mp.exp(z)),"probit":lambda z:mp.ncdf(z)}[law](z)
    def Sf(z): return {"logit":lambda z:1/(1+mp.exp(z)),"cloglog":lambda z:mp.exp(-mp.exp(z)),"probit":lambda z:mp.ncdf(-z)}[law](z)
    def P(z1,z2):
        if z1==-mp.inf and z2==mp.inf: return mp.mpf(1)
        if z1==-mp.inf: return F(z2)
        if z2==mp.inf: return Sf(z1)
        return Sf(z1)-Sf(z2) if z1>0 else F(z2)-F(z1)
    dens={"logit":lambda z:F(z)*Sf(z),"cloglog":lambda z:mp.exp(z-mp.exp(z)),"probit":lambda z:mp.npdf(z)}[law]
    for i in range(len(n)):
        m=mp.fsum(mp.mpf(float(x))*kk for x,kk in zip(X[i],k)); z=lambda v: (m+b*mp.mpf(float(v))) if np.isfinite(v) else (mp.inf if v>0 else -mp.inf)
        top=b*dens(z(s[i])) if s[i]==e[i] else P(z(s[i]),z(e[i]))
        out+=mp.mpf(float(n[i]))*(mp.log(top)-mp.log(P(z(l[i]),z(R[i]))))
    return out
