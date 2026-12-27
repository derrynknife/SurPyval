from ind import *
def lpdf(x,a,b,m):  # ExpoWeibull F=(1-exp(-(x/a)^b))^m
    u=b*np.log(x/a); g=np.where(u<-30,u,np.log(-np.expm1(-np.exp(np.minimum(u,700))))); return np.log(m)+np.log(b)-np.log(x)+u-np.exp(np.minimum(u,700))+(m-1)*g
def lsf(x,a,b,m):
    w=b*np.log(x/a); g=np.where(w<-30,w,np.log(-np.expm1(-np.exp(np.minimum(w,700))))); return np.log(-np.expm1(m*g))
def run(s,rn,cov):
    x,c,tl,tr,Z=data("ExpoWeibull",s,rn,"none"); f0=c==0
    def EW(q):
        z=Z if cov else 0*Z; a=np.exp(q[0]+q[1]*z); b=np.exp(q[2]+q[3]*z); m=np.exp(q[4]+q[5]*z)
        if np.max(b)>1e8: return 1e9
        with np.errstate(all="ignore"): v=np.sum(np.where(f0,lpdf(x,a,b,m),lsf(x,a,b,m))); return -v if np.isfinite(v) else 1e9
    def PL(q):
        z=Z if cov else 0*Z; t=np.exp(q[0]+q[1]*z); k=np.exp(q[2]+q[3]*z)
        if np.any(x[f0]>t[f0]*(1+1e-12)): return 1e6+1e3*np.sum(np.maximum(x-t,0))
        with np.errstate(all="ignore"): v=np.sum(np.where(f0,np.log(k/x)+k*np.log(x/t),np.log1p(-np.minimum((x/t)**k,1)))); return -v if np.isfinite(v) else 1e6
    r=np.random.default_rng(8); N=dict(method="Nelder-Mead",options=dict(maxiter=20000,maxfev=20000,xatol=1e-9,fatol=1e-10,adaptive=True)); lx=np.log(x[f0].max())
    pl=min((minimize(PL,[lx+abs(r.normal())*.3+1e-9,r.normal()*.1*cov,r.normal(0,.5),0],**N) for _ in range(40)),key=lambda t:t.fun)
    ew=sorted((lambda m:(m.fun,m.x.round(3).tolist()))(minimize(EW,[lx+r.normal()*.5,0,r.normal(0.5,1.5),0,r.normal(0,1.5),0],**N)) for _ in range(40))
    chain=[round(-EW([pl.x[0]+3/B,pl.x[1],np.log(B),0,pl.x[2]-np.log(B),pl.x[3]]),5) for B in (1e2,1e3,1e4,1e5,1e6,9e7)]
    print(s,rn,"covariates" if cov else "plain","| power law",round(-pl.fun,5),pl.x.round(4),"| best member found",round(-ew[0][0],5),ew[0][1],"| members towards the power law",chain,flush=True)
run(0,"tied",0); run(1,"running",0); run(0,"tied",1)
