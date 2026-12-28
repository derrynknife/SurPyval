"""python right.py OUT [MODEL..]: the same ends by my own likelihood: the extreme over the region that hangs together with the fit"""
import sys,json,time,numpy as np,models as Q,cases,warnings; warnings.simplefilter('ignore')
from scipy.optimize import minimize
from scipy.stats import chi2,norm
def coords(s,phi):
    """to and from free coordinates: the offset by the log of its gap, positive numbers by their logs, shares as they are"""
    first=min(s.lo[s.c==0]) if s.offset else None; names=s.names(); kind=['g' if n=='gamma' else 'x' if n[:2] in('mu',) else 's' if n[:2]in('lf','f0','w_') else 'l' for n in names]
    def to(p): return np.array([np.log(first-v) if k=='g' else np.log(v) if k=='l' else v for k,v in zip(kind,p)])
    def back(u): return np.array([first-np.exp(v) if k=='g' else np.exp(v) if k=='l' else v for k,v in zip(kind,u)])
    r=np.ptp(s.lo[np.isfinite(s.lo)]); box=[(np.log(r*1e-9),np.log(r*1e7)) if k=='g' else (-40,40) if k=='l' else (None,None) if k=='x' else (0.0,1.0) for k in kind]
    return to,back,box,names
def grad(f,u,box,h=1e-6):
    g=np.empty(len(u))
    for i in range(len(u)):
        d=h*max(1,abs(u[i])); a,b=u.copy(),u.copy(); a[i]-=d; b[i]+=d
        lo,hi=box[i]; 
        if lo is not None: a[i]=max(a[i],lo)
        if hi is not None: b[i]=min(b[i],hi)
        g[i]=(f(b)-f(a))/(b[i]-a[i])
    return g
def ends(k,what,at,al,bd,seed=0,extra=8):
    s=Q.MODELS[k](); m=s.fit(); p0=s.phi(m); to,back,box,names=coords(s,p0); u0=np.clip(to(p0),[b[0] if b[0] is not None else -1e9 for b in box],[b[1] if b[1] is not None else 1e9 for b in box])
    # the package's fit, taken to the top of my own likelihood
    def L(u):
        v=s.nll(back(u)); return v if np.isfinite(v) else 1e10
    q=minimize(L,u0,method='SLSQP',jac=lambda u:grad(L,u,box),bounds=box,options=dict(ftol=1e-14,maxiter=200)); 
    n0=L(u0); 
    if q.fun<n0 and np.max(np.abs(q.x-u0))<.05: u0,n0=q.x,q.fun
    two=bd=='two-sided'; crit=chi2.ppf(1-al,1) if two else norm.ppf(1-al)**2
    # the scale of the thing bounded
    if what=='param':
        i=names.index(at); g=lambda u:u[i]*(-1 if at=='gamma' else 1); natural=lambda y:back(np.where(np.arange(len(u0))==i,y*(-1 if at=='gamma' else 1),u0))[i]
    elif what=='sf': g=lambda u:np.log(max(-s.three(np.array([at]),back(u))[1][0],1e-300)); g_=g; g=lambda u:-g_(u); natural=lambda y:float(np.exp(-np.exp(-y)))
    elif what=='q': g=lambda u:min(s.value('q',at,back(u)),1e12)/abs(s.value('q',at,back(u0))); natural=lambda y:y*abs(s.value('q',at,back(u0)))
    else: g=lambda u:min(s.value('mean',at,back(u)),1e12); natural=lambda y:y
    V=np.linalg.pinv(hess(L,u0,box)); low=np.array([b[0] if b[0] is not None else -1e9 for b in box]); high=np.array([b[1] if b[1] is not None else 1e9 for b in box])
    def wald(u,c,side):
        # from the fit along the way that a Wald bound goes, as far as the region does
        d=side*V@grad(g,u0,box); l=np.sqrt(abs(d@np.linalg.pinv(V)@d)); d=d*np.sqrt(c)/l if l>0 else d
        for t in (.95,.8,.6,.4,.2,.1,.05,.02):
            v=np.clip(u0+t*d,low,high)
            if 2*(L(v)-n0)<=c: return v
        return u
    sds=np.sqrt(np.maximum(np.diag(V),1e-8)); sds=np.minimum(sds,1.0)
    out=[]; rng=np.random.default_rng(seed)
    for side in ([-1,1] if two else [-1] if bd=='lower' else [1]):
        def go(u,c):
            f=lambda u:-side*g(u); con=dict(type='ineq',fun=lambda u:(n0+c/2-L(u)),jac=lambda u:-grad(L,u,box))
            r=minimize(f,u,jac=lambda u:grad(f,u,box),bounds=box,constraints=[con],method='SLSQP',options=dict(ftol=1e-12,maxiter=300))
            return r.x if np.isfinite(r.fun) and 2*(L(r.x)-n0)<=c+1e-5 else None
        def start(u,c):
            # a step inside the region
            for t in 10.0**-np.arange(0,7): 
                v=np.clip(u+t*.3*sds*side*np.sign(grad(g,u,box)),[b[0] if b[0] is not None else -1e9 for b in box],[b[1] if b[1] is not None else 1e9 for b in box])
                if 2*(L(v)-n0)<=c: return v
            return u
        best=u0; way=True
        for c in crit*np.linspace(.1,1,10)**2:
            for st in (best,start(best,c),wald(best,c,side)):
                r=go(st,c)
                if r is not None and side*g(r)>=side*g(best): best=r
        near=side*g(best)
        # other places of the region, by a walk that does not leave it
        u=u0.copy(); far=best
        for j in range(extra):
            for _ in range(6):
                d=rng.normal(size=len(u))*sds; t=0.0
                for step in range(int(rng.integers(1,12))):
                    v=u+(t+.25)*d
                    if any((b[0] is not None and x<b[0]) or (b[1] is not None and x>b[1]) for x,b in zip(v,box)) or 2*(L(v)-n0)>crit: break
                    t+=.25
                u=u+t*d
            r=go(u,crit)
            if r is not None and side*g(r)>side*g(far)+1e-9: far=r
        on=[n for n,x,b in zip(names,far,box) if (b[0] is not None and x-b[0]<1e-6) or (b[1] is not None and b[1]-x<1e-6)]
        out.append([natural(g(best)),natural(g(far)),2*(L(far)-n0),on,dict(zip(names,map(float,back(far))))])
    return out,crit
def hess(L,u,box,h=1e-4):
    n=len(u); H=np.empty((n,n))
    for i in range(n):
        d=np.zeros(n); d[i]=h; H[i]=(grad(L,u+d,box)-grad(L,u-d,box))/(2*h)
    return np.nan_to_num((H+H.T)/2)
if __name__=='__main__':
    out=open(sys.argv[1],'a'); only=sys.argv[2:]
    for i,(k,what,at,al,bd) in enumerate(cases.A):
        if only and k not in only: continue
        t=time.time(); e,crit=ends(k,what,at,al,bd); q=[i,k,what,at,al,bd,e,round(time.time()-t,1)]; out.write(json.dumps(q)+'\n'); out.flush()
        print(q[:6],[(round(a,6),round(b,6),round(d,5),on) for a,b,d,on,_ in e],q[-1],flush=True)
