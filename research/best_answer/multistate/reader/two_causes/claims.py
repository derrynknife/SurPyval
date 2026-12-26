"""Two causes, some failures known only to a window: what the package claims
(a best answer exists, or none does, or this fit is it), against a likelihood
and a search written apart from it. Seeds fixed: 41000 + s.

``python claims.py FROM TO``"""
import sys,json,warnings,time
import numpy as np, surpyval as sp
from scipy.optimize import minimize
from scipy.special import log_ndtr
warnings.simplefilter("ignore"); np.seterr(all="ignore")
GX,GW=np.polynomial.legendre.leggauss(10); GX=(GX+1)/2; GW=GW/2
LAW={"sev":(lambda z:z-np.exp(z),lambda z:-np.exp(z),np.r_[np.arange(-36,-4,4.),np.linspace(-4,3.9,14)]),
 "norm":(lambda z:-z*z/2-.5*np.log(2*np.pi),lambda z:log_ndtr(-z),np.linspace(-9,9,19)),
 "logis":(lambda z:-z-2*np.logaddexp(0,-z),lambda z:-np.logaddexp(0,z),np.r_[np.arange(-36,-6,6.),np.linspace(-6,6,11),np.arange(12,37,6.)])}
KIND={"Weibull":"sev","Exponential":"sev","LogNormal":"norm","LogLogistic":"logis"}
def loglik(P,laws,y1,y2,cause,n):
    """For each (a1,b1,a2,b2) of ``P``; y1<y2 a window, equal a known age; cause -1 running at y1."""
    P=np.atleast_2d(P); out=np.zeros(len(P)); A=P[:,[0,2]]; B=P[:,[1,3]]
    for k in (0,1):
        q=(cause==k)&(y1==y2)
        if q.any(): z=A[:,k,None]+B[:,k,None]*y1[q]; out+=((LAW[laws[k]][0](z)+np.log(B[:,k,None]))*n[q]).sum(1)
        q=((cause!=k)&(y1==y2))|(cause<0)
        if q.any(): out+=(LAW[laws[k]][1](A[:,k,None]+B[:,k,None]*y1[q])*n[q]).sum(1)
        q=(cause==k)&(y1<y2)
        if not q.any(): continue
        j=1-k; cuts=np.concatenate([(LAW[laws[i]][2][None]-A[:,i,None])/B[:,i,None] for i in (0,1)],1)
        lo=np.maximum(y1[q][None],((LAW[laws[k]][2][0]-A[:,k])/B[:,k])[:,None]); lo=np.minimum(lo,y2[q][None])
        e=np.sort(np.clip(cuts[:,None,:],lo[:,:,None],y2[q][None,:,None]),2); e=np.concatenate([lo[:,:,None],e,np.broadcast_to(y2[q][None,:,None],lo.shape+(1,))],2)
        w=np.diff(e,axis=2)[...,None]; y=e[:,:,:-1,None]+w*GX
        f=LAW[laws[k]][0](A[:,k,None,None,None]+B[:,k,None,None,None]*y)+np.log(B[:,k,None,None,None])+LAW[laws[j]][1](A[:,j,None,None,None]+B[:,j,None,None,None]*y)+np.log(w*GW)
        f=f.reshape(f.shape[0],f.shape[1],-1); top=f.max(2,keepdims=True); v=top[...,0]+np.log(np.exp(f-top).sum(2)); v=np.where(np.isfinite(top[...,0]),v,-1e6); out+=(v*n[q]).sum(1)
    return np.where(np.isfinite(out),out,-1e9)
def search(laws,given,D,mid,wide,cap,starts,r,near=None):
    """The best with every free slope in 1/cap .. cap: v = (place, log slope) for each cause, or (level at the middle, log slope)."""
    y=D[0:2]; best=(-np.inf,None); L=np.log(cap)
    def th(v,form):
        v=np.atleast_2d(v); b1=np.exp(v[:,1]) if not given[0] else np.full(len(v),given[0]); b2=np.exp(v[:,3]) if not given[1] else np.full(len(v),given[1])
        a1,a2=(-v[:,0]*b1,-v[:,2]*b2) if form else (v[:,0]-b1*mid,v[:,2]-b2*mid)
        return np.c_[a1,b1,a2,b2]
    def f(v,form):
        h=1e-6; V=np.vstack([v]+[v+h*s*np.eye(4)[i] for i in range(4) for s in (1,-1)]); u=-loglik(th(V,form),laws,*D); return u[0],(u[1::2]-u[2::2])/(2*h)
    for q in range(starts):
        form=q%2==0; big=(mid-wide*4,mid+wide*4+3) if form else (-60.,60.)
        v=np.array([r.uniform(mid-wide,mid+wide) if form else r.uniform(-4,2),r.uniform(-1,min(L,3)),r.uniform(mid-wide,mid+wide) if form else r.uniform(-4,2),r.uniform(-1,min(L,3))])
        if near is not None and q<2: a1,b1,a2,b2=near; v=np.array([-a1/b1,np.log(b1),-a2/b2,np.log(b2)]) if form else np.array([a1+b1*mid,np.log(b1),a2+b2*mid,np.log(b2)])
        bd=[big,(-L,L),big,(-L,L)]; v=np.clip(v,[b[0] for b in bd],[b[1] for b in bd])
        for _ in range(2): o=minimize(f,v,args=(form,),jac=True,method="L-BFGS-B",bounds=bd,options=dict(maxiter=300,ftol=1e-15,gtol=1e-9)); v=o.x
        if -o.fun>best[0]: best=(-float(o.fun),th(o.x,form)[0])
    return best
def sample(s):
    r=np.random.default_rng(41000+s); k=s%6; m=int(r.integers(4,13)); t=np.c_[r.weibull(1.5,m),r.weibull(2.,m)]*r.uniform(4,9,2); c=t.argmin(1); t=t.min(1); g=float(r.integers(1,5)); lo=np.floor(t/g)*g; hi=lo+g
    if k==1: hi=lo+r.integers(1,5,m)
    if k==2: z=float(r.integers(3,7)); lo=np.where(t<z,0,z); hi=np.full(m,z); c=np.where(t<z,c,-1)
    if k==3: lo=np.where(r.random(m)<.4,0,lo); 
    if k==4: hi=np.where(c==1,lo.max()+g,hi); lo=np.where(c==1,np.where(lo<lo.max(),lo.max(),lo),lo)
    if k in(0,5): q=r.random(m)<(.35 if k==0 else .15); lo=np.where(q,np.round(t,1)+.1,lo); hi=np.where(q,lo,hi)
    if k in(0,1,3): q=r.random(m)<.2; c=np.where(q,-1,c); hi=np.where(q,lo,hi); 
    q=(c<0)&(lo<=0); return r,lo[~q],hi[~q],c[~q]
def main():
    from surpyval.multistate._answers import _of_causes
    P=[("Weibull","Weibull"),("LogNormal","LogNormal"),("LogLogistic","LogLogistic"),("Weibull","Exponential"),("Weibull","LogNormal")]
    for s in range(int(sys.argv[1]),int(sys.argv[2])):
        r,lo,hi,c=sample(s)
        if not {0,1}<=set(c.tolist()): continue
        for pair in (P[0],P[1+s%4]):
            t0=time.time(); dists=[getattr(sp,p) for p in pair]; laws=[KIND[p] for p in pair]; given=[1. if p=="Exponential" else 0 for p in pair]
            cc=np.where(c<0,1,np.where(lo<hi,2,0)); e=np.array(["ab"[i] if i>=0 else None for i in c],object); X=np.c_[lo,hi]
            ex=_of_causes(["a","b"],dists,(X,cc,np.ones(len(c)),e,np.zeros(len(c)))); D=(np.log(lo),np.log(hi),c,np.ones(len(c))); fin=np.r_[D[0][np.isfinite(D[0])],D[1]]; mid=float(fin.mean()); wide=float(np.ptp(fin))/2+.3
            o=dict(s=s,pair="/".join(pair),exists=ex.exists,th=ex.theorem[-10:]); jac=-np.log(lo[(lo==hi)&(c>=0)]).sum(); near=None
            try:
                m=sp.ParametricCompetingRisks.fit(X,e,c=cc,dist=dict(zip("ab",dists))); o["fit"]=m.maximum; o["ll"]=-float(m.neg_ll()); q=m.maximum_check(); o["check"]=q.status; o["gap"]=q.gap
                th=[]
                for p,d in zip(pair,"ab"):
                    v=m.models[d].params; th+=[-v[1]*np.log(v[0]),v[1]] if p in("Weibull","LogLogistic") else [np.log(v[0]),1.] if p=="Exponential" else [-v[0]/v[1],1/v[1]]
                near=np.array(th); o["same"]=float(loglik(near,laws,*D)[0]+jac-o["ll"]); o["b"]=[th[1],th[3]]
            except Exception as x: o["fit"]=type(x).__name__
            if ex.exists is None and o.get("check") not in("proven","verified"): print(json.dumps(o),flush=True); continue
            o["caps"]=[]
            for cap in ((10,40,160) if ex.exists is not True or "single" else (40,)):
                best,at=search(laws,given,D,mid,wide,cap,14,np.random.default_rng(s*7+cap),near); near=at if near is None or best+jac>(o.get("ll",-1e9)+1e-9) else near
                o["caps"].append([cap,round(best+jac,9),[round(float(at[1]),4),round(float(at[3]),4)]])
            o["t"]=round(time.time()-t0,1); print(json.dumps(o),flush=True)
if __name__=="__main__": main()
