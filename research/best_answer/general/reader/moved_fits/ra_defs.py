import sys; sys.argv=["move.py","x","0","0"]
exec(open("move.py").read())
from scipy.optimize import minimize
def dat(s):
    r=np.random.default_rng(5000+s); n=int(r.integers(6,16)); x=np.round(r.weibull(1.5,n)*10+1,1); c=(r.random(n)<.2).astype(int); z=np.round(r.normal(size=n),1)
    if s%3==0: z[np.argmin(x)]=-6.; c[np.argmin(x)]=0
    return x,c,z+r.choice([20.,60.,300.])
# LogLogistic baseline with a level exp(g) at the mean of Z: H = exp(g+b(z-zm)) log(1+(x/a)^k)
def ll(la,lk,g,b,x,c,z,logistic=False):
    k=np.exp(lk); u=k*((x-la) if logistic else (np.log(x)-la)); eta=g+b*(z-z.mean()); H0=np.logaddexp(0,u)
    lh=lk-(0 if logistic else np.log(x))+u-H0
    return float(np.sum((c==0)*(eta+lh))-np.sum(np.exp(eta+np.where(u<-30,u,np.log(np.maximum(H0,1e-300))))))
for q,s in ():
    x,c,z=dat(s); lg=q=="Logistic"
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); m=sp.PH(D(q)).fit(x,Z=z[:,None],c=c)
    p=m.params; print("==",q,s,"n",x.size,"x",sorted(x)[:4],m.maximum,p,"ll",-m.neg_ll(),"exists",getattr(m,"maximum_exists","-"),[str(a.message)[:100] for a in w])
    k=m.maximum_check() if hasattr(m,"maximum_check") else None; print("   ",k and (k.status,k.why[:200]))
    for lk in np.arange(-2,26,2.):
        best=-1e99
        # g is tied to the level: profile over (la,g,b); a location moves with the level, starts at each age and below
        v_=20*np.exp(-lk)
        for la0 in np.r_[(np.sort(x)[:3] if lg else np.log(np.sort(x)[:3]))-0*1e-3-v_,(x.mean() if lg else np.log(x).mean()),(x.min()-5 if lg else np.log(x.min())-2)]:
            for g0 in (0.,-lk,-lk-2):
                u=minimize(lambda v:-ll(v[0],lk,v[1],v[2],x,c,z,lg),[la0,g0,0.],method="Nelder-Mead",options=dict(maxiter=3000,xatol=1e-12,fatol=1e-12))
                if np.isfinite(u.fun) and -u.fun>best: best=-u.fun; at=u.x
        print("   log shape %4.0f: %.5f"%(lk,best),np.round(at,4))
