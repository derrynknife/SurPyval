"""Theorem 4 likewise: the largest part beside another Weibull (true shares), failures and running units; its (a,b) and the weights of the rows chosen so that both slope equations hold; the least second derivative along the turn about y_p."""
import sys,time,numpy as np; r=np.random.default_rng(int(sys.argv[1])); T=float(sys.argv[2]); t0=time.time(); low=[]; cnt=0; bad=0
while time.time()-t0<T:
    M=int(r.integers(2,8)); K=int(r.integers(1,4)); b=1.
    g=r.exponential(3,M-1)+r.choice([4.,4.5,5,6,8]); y=np.r_[0,np.cumsum(g)]; a=y[r.integers(M)]+r.uniform(-3,3)
    q=r.uniform(.001,1,K)**r.choice([1,3]); A=r.uniform(y[0]-3/q,y[-1]+3/q); w=np.exp(r.normal(size=K)*4); w0=np.exp(r.normal()*4)
    def s(bk,ak): z=bk*(y-ak); return z,np.exp(np.minimum(z,690))
    z,x=s(b,a); lf=np.log(w0)+z-x; lS=np.log(w0)-x
    of=np.logaddexp.reduce([np.log(w[k])+np.log(q[k])+s(q[k],A[k])[0]-s(q[k],A[k])[1] for k in range(K)]); oS=np.logaddexp.reduce([np.log(w[k])-s(q[k],A[k])[1] for k in range(K)])
    R=1/(1+np.exp(np.clip(of-lf,-700,700))); rho=1/(1+np.exp(np.clip(oS-lS,-700,700)))
    # unknown counts n_i,m_i >=0 : the slopes are linear in them. pick two rows to solve for
    ok=False
    for _ in range(30):
        n=np.where(r.random(M)<.7,r.choice([1.,1,2,3]),0.); m=np.where(r.random(M)<.5,np.exp(r.normal()*r.choice([0,2,4])),0.)
        rows=[("f",i) for i in range(M)]+[("s",i) for i in range(M)]
        def cols(p): 
            t=z-z[p]; F=np.array([R*(1-x),R*(1+t*(1-x))]); G=np.array([-rho*x,-rho*t*x]); return np.c_[F,G]
        p=int(np.max(np.flatnonzero(x<=3.6),initial=0)); C=cols(p); v=np.r_[n,m]; i,j=r.choice(2*M,2,replace=False); v[[i,j]]=0
        B=C[:,[i,j]]; S=np.abs(B).max(0)
        if (S==0).any() or abs(np.linalg.det(B/S))<1e-10: continue
        v[[i,j]]=np.linalg.solve(B/S,-C@v)/S
        if (v<-1e-15).any() or not np.isfinite(v).all(): continue
        if (np.abs(C@v)>1e-9*(np.abs(C)@v)).any() or max(np.abs(of-lf)[n>0].max(initial=0),np.abs(oS-lS)[m>0].max(initial=0),z[(n>0)|(m>0)].max(initial=0))>600: continue
        n,m=v[:M],v[M:]; keep=(n>0)|(m>0)
        if keep.sum()<2 or (n>0).sum()<2: continue
        ok=True; break
    if not ok: continue
    Y=y[keep]; d=np.min(np.diff(Y)); n0=min(np.min(n[n>0]),np.min(m[m>0],initial=np.inf)); nu=n.max()/n0; mm=m.sum(); L=max(d,2.0001)
    past=d>=nu+3 and np.exp(min(d,700))>=8*mm/n0*d*d
    kk=np.flatnonzero(keep)
    if not (x[kk]<=3.6).any(): bad+=100000; print("no such age?"); continue
    p=kk[np.max(np.flatnonzero(x[kk]<=3.6))]; t=z-z[p]
    f1=1+t*(1-x); f2=t*(1-x)-t*t*x; g1=-t*x; g2=-(t+t*t)*x
    D=np.sum(n*R*((1-R)*f1**2+f2))+np.sum(m*rho*((1-rho)*g1**2+g2)); sc=np.sum(n*R*(1+abs(f1)))+np.sum(m*rho*abs(g1))
    if past: cnt+=1; low.append((D/sc,d,nu,mm/n0)); bad+=D<=0
print("points past the limit of Theorem 4 with both slopes 0:",cnt,"not above 0:",bad,"least",sorted(low)[:3])
