import sys; sys.path.append(sys.argv[1]); import mpmath as mp; mp.mp.dps=60
"""Three series, lives censored inside their windows: against sums over the box of my own (Clayton)."""
import itertools,numpy as np,surpyval as sp,warnings; warnings.simplefilter("ignore"); from surpyval.multivariate import Clayton,Gaussian; inf=np.inf; W=[sp.Weibull.from_params([a,1.3]) for a in (1.,1.2,.9)]; w=[]; r=np.random.default_rng(5); g=r.gamma(.5,1,(14,1)); U=(1+r.exponential(size=(14,3))/g)**-.5; X=(-np.log(U))**.77+.05; c=np.zeros((14,3),int); t=np.full((14,3,2),[-inf,inf])
for i in range(14):
    for d in range(3):
        q=r.random()
        if q<.3: c[i,d]=-1; t[i,d,0]=X[i,d]*r.uniform(.2,.95)
        elif q<.6: c[i,d]=1; t[i,d,1]=X[i,d]*r.uniform(1.1,3)
        elif q<.7: c[i,d]=1; t[i,d,0]=X[i,d]*.5
        else: c[i,d]=-1 if q<.8 else 1
xl,xr,c2=X.copy(),X.copy(),c.copy(); a=(c==-1)&np.isfinite(t[...,0]); b=(c==1)&np.isfinite(t[...,1]); xl[a]=t[...,0][a]; xr[b]=t[...,1][b]; c2[a|b]=2
for nm,f in (("Clayton",Clayton),("Gaussian",Gaussian)):
    for kw in (dict(c=c),dict(c=c2,xl=xl,xr=xr)):
        try: m=f.fit(X,t=t,margins=W,**kw); th=float(np.ravel(m.params)[0]); print(nm,"as censored" if "xl" not in kw else "as intervals",m.maximum,np.round(np.ravel(m.params),6).tolist(),float(m.neg_ll()))
        except Exception as e: print(nm,type(e).__name__,str(e)[:200]); continue
        if nm=="Clayton":
            C=lambda u:mp.mpf(0) if min(u)<=0 else (sum(mp.mpf(v)**-mp.mpf(th) for v in u)-len(u)+1)**(-1/mp.mpf(th)); T=0
            for i in range(14):
                lo=[];hi=[];L=[];H=[]
                for d in range(3):
                    F=lambda y:float(W[d].ff(y)) if 0<y<inf else (0. if y<=0 else 1.); L.append(F(t[i,d,0])); H.append(F(t[i,d,1])); x=F(X[i,d]); lo.append(max(L[-1],0) if c[i,d]==-1 else x); hi.append(x if c[i,d]==-1 else H[-1])
                box=lambda p,q:sum((-1)**(3-sum(k))*C([q[j] if k[j] else p[j] for j in range(3)]) for k in itertools.product((0,1),repeat=3)); T-=float(mp.log(box(lo,hi)/box(L,H)))
            print("   my own sum there",T)
