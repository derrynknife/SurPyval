"""Offset fits and mixture-cure fits, each head by itself. python ofit.py O|M SEED SETS OUT"""
import pickle,sys,time,warnings,numpy as np,surpyval as sp
part,seed,sets,out=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
rng=np.random.default_rng([seed,ord(part)]); res={}; np.seterr(all="ignore")
L=dict(W=sp.Weibull,L=sp.LogNormal,E=sp.Exponential,G=sp.Gamma,O=sp.LogLogistic)
for i in range(sets):
    if part=="O":
        m=int(rng.integers(4,25)); x=np.round([rng.weibull(1.5,m)*30+20,rng.normal(50,5,m),np.exp(rng.normal(2,1,m)),rng.gamma(2,10,m)+15][i%4],1)+.1
        c=np.zeros(m,int)
        if i%3==1: c[rng.random(m)<.3]=1
        if i%3==2: c[rng.random(m)<.2]=-1
        jobs=[(k,lambda k=k:getattr(sp,k).fit(x,c=c,offset=True)) for k in("Gamma","InverseGaussian","Weibull","LogNormal","LogLogistic")]; d=dict(x=x,c=c)
    else:
        m=int(rng.integers(12,60)); Z=rng.normal(size=(m,1)).round(2) if i%2 else rng.integers(0,2,(m,1))*1.
        if np.ptp(Z)==0: Z[0]+=1
        share=[1.,.95,.7,.5][i%4]; T=10*rng.weibull(1.5,m)*np.exp(.4*Z[:,0]); T[rng.random(m)>share]=np.inf
        C=rng.uniform(5,[15,40,80][i%3],m); x=np.round(np.minimum(T,C),2)+.01; c=(T>C).astype(int); d=dict(x=x,c=c,Z=Z)
        kk=[list(L)[i%5],list(L)[(i+2)%5]]
        jobs=[(k+tag,lambda k=k,p=p:sp.MixtureCure(L[k]).fit(x,Z,c=c,covariates=p)) for k in kk for tag,p in((" life",{L[k].parameter_names[0]:[0]}),(" share",{"lfp_p":[0]}),(" both",{L[k].parameter_names[0]:[0],"lfp_p":[0]}))]
    for nm,f in jobs:
        t=time.time()
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter("always")
            try:
                q=f(); r=dict(p=np.r_[np.atleast_1d(q.params),float(getattr(q,"gamma",0) or 0)],v=-float(q.neg_ll()),m=q.maximum,ex=getattr(q,"maximum_exists",None),e="")
            except Exception as e: r=dict(p=None,v=None,m=type(e).__name__,ex=None,e=str(e)[:300])
        r["w"]=[str(z.message) for z in W]; r["t"]=time.time()-t; r["d"]=d; res[i,nm]=r
    if i%10==0: pickle.dump(res,open(out,"wb"))
pickle.dump(res,open(out,"wb"))
