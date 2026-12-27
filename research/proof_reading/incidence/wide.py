"""Do the causes add up to all failures? Many laws, offsets, masses at 0; ordinary shapes and very small ones; and are ordinary ones left to the bit."""
import sys,json,time,warnings,numpy as np,surpyval as sp; from surpyval.univariate.competing_risks import ParametricCompetingRisks as PCR
r=np.random.default_rng(20461402); out=[]; n0,n1=int(sys.argv[1]),int(sys.argv[2]); mixm=sp.MixtureModel.fit(np.r_[1.,2,3,50,60,70],dist=sp.Weibull,m=2)
for i in range(n1):
    m=int(r.choice([2,2,3])); small=i%2==0; ms=[]; names=[]
    for _ in range(m):
        s=10**r.uniform(-3.5,-1.3) if small else 10**r.uniform(-.7,.8); sc=10**r.uniform(-1,2); l=str(r.choice(["Weibull","LogLogistic","LogNormal","Gamma","ExpoWeibull","Normal","Exponential","mixture","Gumbel"],p=[.25,.13,.13,.13,.13,.05,.08,.05,.05])); kw={}
        u=r.random(); g=float(r.choice([1.,2.,.5])); f0=float(r.uniform(.02,.3)); lf=float(r.uniform(.3,.9)); hr=float(10**r.uniform(-1,1))
        if l not in("Normal","mixture","Gumbel"):
            if u<.12: kw["gamma"]=g
            elif u<.22: kw["f0"]=f0
            elif u<.34: kw["lfp_p"]=lf
            elif u<.42: kw["hr"]=hr
            elif u<.47: kw.update(f0=f0,lfp_p=lf)
        p={"Weibull":[sc,s],"LogLogistic":[sc,s],"LogNormal":[np.log(sc),1/s],"Gamma":[s,1/sc],"ExpoWeibull":[sc,s,float(10**r.uniform(-.5,.5))],"Normal":[sc,sc/3],"Exponential":[1/sc],"Gumbel":[sc,sc/4],"mixture":None}[l]
        try: ms.append(mixm if p is None else getattr(sp,l).from_params(p,**kw)); names.append([l,p,kw])
        except Exception as e: ms.append(sp.Weibull.from_params([sc,s])); names.append(["Weibull",[sc,s],{}])
    t=np.array([1e-9,.7,3.,1e3,np.inf]) if i%3 else np.array([3.,1e200]); pc=PCR.from_fitted(dict(enumerate(ms))); t0=time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: got=[np.asarray(pc.cif(t,k),float).tolist() for k in range(m)]; ff=np.asarray(pc.ff(t),float).tolist()
        except Exception as e: got=type(e).__name__+str(e)[:100]; ff=None
    out.append([i,names,t.tolist(),got,ff,sorted({str(v.message)[:120] for v in w}),time.time()-t0]); json.dump(out,open(sys.argv[3],"w"))
