import json,sys,warnings,time,numpy as np,surpyval as sp
np.seterr(all="ignore"); import inspect
out=open(sys.argv[1],"w")
def sets():
    for s in range(5):
        rng=np.random.default_rng([s,29]); N=30; cure=rng.random(N)<.4; x=np.where(cure,np.inf,rng.weibull(1.7,N)*10); t=rng.uniform(5,25,N); c=(x>t)*1; y=np.round(np.minimum(x,t),2)+.01
        yield f"plain{s}",dict(x=y,c=c); yield f"late{s}",dict(x=y,c=c,tl=np.where(rng.random(N)<.5,y*.3,0.)); yield f"small{s}",dict(x=y*1e-6,c=c); yield f"large{s}",dict(x=y*1e6,c=c); yield f"allfail{s}",dict(x=y,c=0*c); yield f"norunoff{s}",dict(x=np.r_[y,y.max()+rng.random(5)],c=np.r_[c,np.zeros(5,int)])
    yield "one age",dict(x=[5.,5,5,7,8],c=[0,0,0,1,1]); yield "one failure",dict(x=[5.,7,8,9],c=[0,1,1,1]); yield "two",dict(x=[5.,6,9],c=[0,0,1]); yield "alike",dict(x=[5.]*6,c=[0]*6); yield "one age late",dict(x=[5.,5,7],c=[0,0,1],tl=[0,2.,0]); yield "one range",dict(x=[[5,5],[4,6],[7,7]],c=[0,2,1]); yield "all run",dict(x=[5.,6],c=[1,1]); yield "ties",dict(x=[2.,2,4,4,9,9],c=[0,0,0,0,1,1])
for n,d in sets():
    for f in ("Weibull","Rayleigh","Gamma","LogNormal","InverseGaussian","LogLogistic","BirnbaumSaunders"):
        t=time.time()
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter("always")
            try: m=sp.PromotionTime(getattr(sp,f)).fit(**d) if inspect.isclass(sp.PromotionTime) or callable(sp.PromotionTime) else sp.PromotionTime.fit(dist=getattr(sp,f),**d); r=dict(ll=-float(m.neg_ll()),max=m.maximum,p=np.asarray(m.params,dtype=float).tolist())
            except Exception as e: r=dict(err=type(e).__name__,msg=str(e))
        r.update(name=n,f=f,t=time.time()-t,w=sorted({str(w.message) for w in W})); out.write(json.dumps(r,default=float)+"\n"); out.flush()
