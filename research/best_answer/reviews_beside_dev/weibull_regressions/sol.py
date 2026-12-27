"""The solver of Weibull regressions (regression/_direct_weibull.solve) beside its likelihood written out here in 60 digits: value, how far below the least it can go (Newton's steps in 60 digits), the reported gap, parameters in standard errors, information.
sol.py FIRST LAST"""
import numpy as np,surpyval as sp,sys,mpmath as mp,collections,time
try: from surpyval.univariate.regression._direct_weibull import solve
except ImportError: solve=None
mp.mp.dps=60; INF=np.inf
def sample(s):
    r=np.random.default_rng([9800,s]); n=int(r.choice([4,5,6,8,12,25])); p=int(r.integers(1,4)); p=min(p,n-3) if n>4 else 1
    how=r.choice(["normal","group","mix","close","far","big"]); Z=r.normal(size=(n,p))
    if how=="group": Z=r.integers(0,3,(n,p))*1.
    if how=="mix": Z[:,0]=r.integers(0,2,n)
    if how=="close" and p>1: Z[:,1]=Z[:,0]+10.**-r.integers(1,7)*Z[:,1]
    if how=="far": Z=Z+10.**r.integers(1,6)
    if how=="big": Z=Z*10.**r.integers(-8,8,p)
    b=r.choice([.3,1,2,8,60]); sd=np.where(Z.std(0)>0,Z.std(0),1); x=10*np.exp(-((Z-Z.mean(0))/sd)@r.normal(0,.5,p)/b)*r.weibull(b,n)
    u=r.choice(["","round","ties"],p=[.6,.2,.2])
    if u=="round": x=np.ceil(x)
    if u=="ties": x[:n//2]=x[0]
    k=r.choice(["exact","run","left","int","all"]); c=np.zeros(n,int); X=np.c_[x,x]
    if k in("run","all"): m=r.random(n)<.4; c[m]=1; X[m]*=r.uniform(.3,1,(m.sum(),1))
    if k in("left","all"): m=(r.random(n)<.3)&(c==0); c[m]=-1; X[m]*=r.uniform(1,2,(m.sum(),1))
    if k in("int","all"):
        m=(r.random(n)<(.4 if k=="all" else .8))&(c==0); w=10.**-r.uniform(-.3,5,n); X[m,0]*=1/(1+w[m]); X[m,1]*=(1+w[m]); c[m&(X[:,1]>X[:,0])]=2
    X=X*10.**r.choice([0,0,0,-3,5,100,-100,250,-250]); N=[np.ones(n,int),r.integers(1,5,n),10**r.integers(0,6,n)][r.integers(0,3)]
    return X,Z,c,N,(how,k,u)
def nll(rows,b,la,g,aft):
    """minus the log-likelihood; la = log alpha"""
    t=mp.mpf(0)
    for lo,hi,z,c,n in rows:
        s=mp.fsum(q*v for q,v in zip(g,z)); H=lambda y:mp.exp(b*(y-la)+(b*s if aft else s))
        if c==0: h=H(lo); t+=n*(h-mp.log(h)-mp.log(b)+lo)
        elif c==1: t+=n*H(lo)
        elif c==-1: t-=n*mp.log(-mp.expm1(-H(hi)))
        else: h=H(lo); t+=n*(h-mp.log(-mp.expm1(h-H(hi))))
    return t
def grad_hess(f,v):
    k=len(v); h=[mp.mpf(10)**-18*(abs(q) if q else mp.mpf(1)) for q in v]; f0=f(v); F={}
    def at(*mv):
        w=list(v)
        for j,s in mv: w[j]+=s*h[j]
        return f(w)
    up=[at((j,1)) for j in range(k)]; dn=[at((j,-1)) for j in range(k)]
    G=mp.matrix([ (up[j]-dn[j])/(2*h[j]) for j in range(k)]); H=mp.matrix(k)
    for i in range(k):
        H[i,i]=(up[i]+dn[i]-2*f0)/h[i]**2
        for j in range(i): H[i,j]=H[j,i]=(at((i,1),(j,1))+at((i,-1),(j,-1))-at((i,1),(j,-1))-at((i,-1),(j,1)))/(4*h[i]*h[j])
    return f0,G,H
if __name__=="__main__":
    C=collections.Counter(); W=collections.defaultdict(float); t0=time.time()
    for s in range(int(sys.argv[1]),int(sys.argv[2])):
        X,Z,c,N,kind=sample(s)
        d=sp.SurpyvalData(X,c,N,group_and_sort=False); d.add_covariates(Z)
        for K,aft in (("Proportional Hazard",0),("Accelerated Failure Time",1)):
            try: q=solve(K,sp.Weibull,d)
            except Exception as e: print("RAISED",s,kind,type(e).__name__,e); C["raised"]+=1; continue
            if q is None: C["none "+kind[0]]+=1; continue
            C["solved"]+=1
            rows=[(mp.log(mp.mpf(float(a))),mp.log(mp.mpf(float(b_))),[mp.mpf(float(v)) for v in z],int(k),int(n)) for (a,b_),z,k,n in zip(X,Z,c,N)]
            P=[mp.mpf(float(v)) for v in q.params]; f=lambda v:nll(rows,v[1],mp.log(v[0]),v[2:],aft)
            f0,G,H=grad_hess(f,P)
            try: D=[mp.sqrt(H[j,j]) for j in range(len(P))]; R=mp.matrix(len(P))
            except Exception: D=None
            ok=D is not None and all(mp.im(v)==0 and v>0 for v in D)
            if ok:
                for i in range(len(P)):
                    for j in range(len(P)): R[i,j]=H[i,j]/D[i]/D[j]
                try: mp.cholesky(R,tol=mp.mpf(10)**-45); I=mp.inverse(R)
                except Exception as e: ok=False
            if not ok: print("NOT CONVEX THERE",s,kind,K); C["not convex"]+=1; continue
            g_=mp.matrix([G[j]/D[j] for j in range(len(P))]); u_=I*g_; lam2=(g_.T*u_)[0]; st=[-u_[j]/D[j] for j in range(len(P))]; cv=[I[j,j]/D[j]**2 for j in range(len(P))]
            best=[p+st[j] for j,p in enumerate(P)]; f1=f(best) if best[0]>0 and best[1]>0 else f0
            size=max(abs(float(f0)),float(N.sum())); off=float(f0-min(f1,f0)); 
            ev=float(abs(mp.mpf(q.neg_ll)-f0))/size; es=float(mp.sqrt(lam2)); Hi=q.information
            eh=max(float(abs(mp.mpf(float(Hi[i,j]))-H[i,j])/(D[i]*D[j])) for i in range(len(P)) for j in range(len(P)))
            try:
                Ci=np.linalg.inv(Hi/np.outer(np.sqrt(np.diag(Hi)),np.sqrt(np.diag(Hi)))); sd=np.sqrt(np.diag(Ci)/np.diag(Hi)); ec=max(abs(float(mp.mpf(float(sd[j]))/mp.sqrt(cv[j])-1)) for j in range(len(P)))
            except Exception: ec=9
            for nm,v in (("value",ev),("off, in standard errors",es),("information",eh),("standard errors "+("close" if kind[0]=="close" else "else"),ec),("off/size",off/size)):
                if v>W[nm]: W[nm]=v; print(f"  worst {nm} {v:.2e}",s,kind,K[:4],len(c),flush=True)
            if off>q.gap: C["off above the gap"]+=1; print("GAP TOO SMALL",s,kind,K,off,q.gap)
            C["looks>25"]+=q.evaluations>25
    print(dict(C),dict(W),round(time.time()-t0))
