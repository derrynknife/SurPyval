import numpy as np,warnings,surpyval as sp,inspect; warnings.simplefilter("ignore"); Gz=sp.Gompertz
def ll(m):
    v=getattr(m,"_neg_ll",None); v=m.neg_ll if v is None else v; return -float(v() if callable(v) else v)
for s in range(6):
    r=np.random.default_rng([9093,s]); Z=r.normal(size=(90,1)); x=np.log1p(.1*r.exponential(1,90)/(.03*np.exp(.4*Z[:,0])))/.1; e=np.where(r.random(90)<.5,"a","b").astype(object); xl=np.floor(x/4)*4; o=[]; q=[]; w=[]
    mid=x/2; i=np.repeat(np.arange(90),2); start=np.c_[0*x,mid].ravel(); stop=np.c_[mid,x].ravel(); ev=np.c_[0*x,1+0*x].ravel(); zz=np.c_[Z[:,0],Z[:,0]+(np.arange(90)%2)].ravel()[:,None]
    for k in (1.,1e-3,300.,1e4,1e6):
        for lst,f,D in ((o,lambda:sp.ParametricCompetingRisksRegression.fit(None,xl=xl*k,xr=(xl+4)*k,Z=Z,e=e,model=sp.PH(Gz)),0),(q,lambda:sp.ParametricCompetingRisksRegression.fit(x*k,Z=Z,e=e,model=sp.PH(Gz)),90),(w,lambda:sp.AFT(Gz).fit_tvc(i=i,xl=start*k,xr=stop*k,c=(ev==0).astype(int),Z=zz),90)):
            KW="baseline"
            try: m=f(); lst.append("%.5f %s"%(ll(m)+D*np.log(k),str(getattr(m,"maximum",""))[:5]))
            except Exception as ex: lst.append("REF "+str(ex)[:70])
    print(s,"CR interval","|".join(o)); print(s,"CR exact","|".join(q)); print(s,"AFT tvc","|".join(w),flush=True)
