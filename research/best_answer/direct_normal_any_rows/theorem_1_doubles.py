# Lemma 1 and Theorem 1 tried: normal laws in windows, by sums over many places
import numpy as np
rng=np.random.default_rng(12); g,w=np.polynomial.legendre.leggauss(60); worst=0; said=bad=0
def law(h,k,a,b):
    lo,hi=a,b; m=h/k; s=k**-.5
    if not np.isfinite(lo): lo=min(m,hi)-40*s if np.isfinite(hi) else m-40*s
    if not np.isfinite(hi): hi=max(m,lo)+40*s
    top=np.clip(m,lo,hi); r=min(s,1/max(abs(h-k*top),1e-300)); lo=max(lo,top-60*r-40*s*(abs(top-m)<1e-9)); hi=min(hi,top+60*r+40*s*(abs(top-m)<1e-9))
    e=np.linspace(lo,hi,41); y=(e[:-1,None]+(e[1:]-e[:-1])[:,None]*(g+1)/2).ravel(); W=((e[1:]-e[:-1])[:,None]*w/2).ravel()
    l=h*(y-top)-k*(y*y-top*top)/2; c=l.max(); p=W*np.exp(l-c); Z=p.sum(); return y,p/Z,np.log(Z)+c+h*top-k*top*top/2
for t in range(3000):
    n=int(rng.integers(2,8)); y=rng.normal(size=n)*2; L=np.where(rng.random(n)<.5,y-10**rng.uniform(-3,1,n),-np.inf); U=np.where(rng.random(n)<.5,y+10**rng.uniform(-3,1,n),np.inf); N=10**rng.uniform(-2,1,n)
    th=np.array([rng.normal()*2,10**rng.uniform(-2,1.5)])
    def F(th,full=False):
        f=0;G=np.zeros(2);H=np.zeros((2,2))
        for yi,a,b,ni in zip(y,L,U,N):
            z,p,A=law(*th,a,b); T=np.c_[z,-z*z/2]; m=p@T; D=T-m; f+=ni*(A-th[0]*yi+th[1]*yi*yi/2); G+=ni*(m-[yi,-yi*yi/2]); H+=ni*(D.T*p)@D
        return (f,G,H)
    f,G,H=F(th)
    # near the best: a few Newton steps
    for _ in range(40):
        s=-np.linalg.solve(H,G); lam=np.sqrt(max(-G@s,0)); r=1.
        while th[1]+r*s[1]<=0: r/=2
        while r>1e-12:
            q=F(th+r*s)
            if q[0]<=f-r*lam**2/10+1e-13: break
            r/=2
        prev=(th,f,lam,H); th=th+r*s; f,G,H=q
        Lam=1620/np.sqrt(N.min()); u=prev[2]*Lam
        if 1e-9<prev[2] and u<=.5: hist=(prev,u,Lam); said+=1
        else: hist=None
        if prev[2]<1e-9 or not 1e-9<th[1]<1e9: break
        if hist and hist[0][1]-f>(u+(1-u)*np.log1p(-u))/Lam**2*(1+1e-6)+4e-15*float(np.sum(N*(1+abs(th[0]*y)+th[1]*y*y))): bad+=1
print("looks at which the theorem speaks",said,"broken",bad)
