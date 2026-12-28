"""Fits with an offset by spacings and least squares. fall.py OUT N PART OF"""
import sys,json,time,warnings,numpy as np,surpyval as sp
L=["ExpoWeibull","Weibull","LogNormal","LogLogistic","Gamma","InverseGaussian","BirnbaumSaunders","Gompertz","Rayleigh"]
out=open(sys.argv[1],"w"); P,Q=int(sys.argv[3]),int(sys.argv[4])
def data(i):
    r=np.random.default_rng([281227,8,i]); nm=L[int(r.choice(9,p=[.3,.15,.15,.12,.12,.05,.05,.03,.03]))]; how=("MPS","MSE")[i%2]; m=int(r.choice([5,8,12,30,60])); s=r.choice(["left","normal","wei","tie","right"])
    x={"left":lambda:20-r.weibull(1.3,m)*3,"normal":lambda:r.normal(20,3,m),"wei":lambda:r.weibull(3.4,m)*10+5,"tie":lambda:np.where(r.uniform(size=m)<.4,11.,r.uniform(1,12,m)),"right":lambda:r.weibull(1.2,m)*10+3}[s](); x=np.maximum(x,.1)
    if r.uniform()<.4: x=np.round(x,1)
    x=x*10.**r.choice([0,0,0,-6,6]); c=(r.uniform(size=m)<r.choice([0,0,.3,.6]))*1; c[np.argmin(x)]=0; c[int(r.integers(m))]=0; n=r.integers(1,4,m) if r.uniform()<.2 else np.ones(m,int); fx={}
    if nm=="ExpoWeibull" and r.uniform()<.6: fx={"mu":float(r.choice([1.,1.,.5,2.]))}
    return nm,how,x,c,n,fx,s
if __name__=="__main__":
    for i in range(P,int(sys.argv[2]),Q):
        nm,how,x,c,n,fx,s=data(i); t=time.time(); o=dict(i=i,nm=nm,how=how,s=s,m=len(x),fx=fx)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                m=getattr(sp,nm).fit(x,c=c,n=n,how=how,offset=True,fixed=fx or None); o.update(g=float(m.gamma),p=[float(v) for v in m.params],f=float(m.res.fun) if getattr(m,"res",None) is not None else None,mx=m.maximum,ex=m.maximum_exists,r=float((x[c==0].min()-m.gamma)/np.ptp(x)))
            except Exception as e: o["err"]=type(e).__name__+str(e)[:80]
        o["w"]=[str(v.message)[:170] for v in w if issubclass(v.category,UserWarning)]; o["t"]=time.time()-t; out.write(json.dumps(o)+"\n"); out.flush()
