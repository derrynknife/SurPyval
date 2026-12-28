import warnings,numpy as np,surpyval as sp,sys; warnings.simplefilter("ignore"); from scipy.optimize import minimize; from scipy.special import log_ndtr
exec(open("cprof.py").read().split("if sys.argv[1]")[0])
for (j,vals) in(((1,4),[8.6e-5,8.86348449277506e-05,9.2e-5,1.5e-4]),((1,3),[-13000.,-13351.595182347952,-13800.,-2e4])):
    d,x,kw,cv,a=data(*j); M=sp.PromotionTimeCure(sp.LogNormal,covariates=cv).fit(x,**kw); Z=kw["Z"]; s=Z.std(0); m=Z.mean(0); c=kw["c"]; n=kw.get("n",np.ones(len(x))); y=np.log(x); U=-(Z-m)/s; print(j,kw.keys(),M.params,M.neg_ll())
    # w: H at the mean at the middle time (log), log slope there in y, log theta, scaled coefs
    y0=np.median(y)
    def nll(ls,lh,lth,g):  # ls log sigma; choose mu so theta Phi((y0-mu)/s)=exp(lh)
        si=np.exp(ls); 
        from scipy.special import ndtri_exp
        q=lh-lth
        if q>=-1e-12: return 1e12
        z0=ndtri_exp(q); z=(y-U@g-y0)/si+z0; lH=lth+log_ndtr(z); H=np.exp(lH); lf=lth-.5*z*z-.5*np.log(2*np.pi)-ls-y
        v=np.where(c==0,lf-H,np.where(c==1,-H,np.log(-np.expm1(-H)))); r=-np.sum(n*v); return r if np.isfinite(r) else 1e12
    def best(fix):
        b=9e9; r=np.random.default_rng(3)
        for t in(0.,.5,1.,1.3,1.6,1.9,2.2,2.6):
            for u in range(3):
                w=np.r_[np.log(max(.3,np.sqrt(2*t)*.5))+r.normal()*.4,r.normal()*.5,r.normal()*.3]
                f=lambda w:nll(w[0],w[1],t,np.array([fix*s[0],w[2]]))
                for _ in range(3): o=minimize(f,w,method="Nelder-Mead",options=dict(maxiter=3000,xatol=1e-9,fatol=1e-11)); w=o.x
                if o.fun<b: b=o.fun; at=t
        o2=2*(b-M.neg_ll()); return o2,"log theta",at
    print("  fit",best(M.params[3])); [print("  ",v,best(v),flush=True) for v in vals]
