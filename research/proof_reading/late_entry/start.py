"""Where the start of a Weibull is refused and every unit entered late."""
import warnings,numpy as np,surpyval as sp
def go(tag,*a,f=sp.WeibullAH,**k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=f.fit(*a,**k); print(tag,"|",m.maximum,np.round(m.params,4),round(-float(m.neg_ll()),5),[str(v.message)[:70] for v in w])
        except Exception as e: print(tag,"|",type(e).__name__,str(e)[:420])
x=np.array([1.,1,10,10]);c=[0,0,1,1];Z=np.array([[0.],[0],[1],[-1]]);tl=np.array([.5,.5,1,1])
go("page",x,Z,c=c,tl=tl); go("page, shape held at 2",x,Z,c=c,tl=tl,fixed={"beta":2.}); go("page, coef held",x,Z,c=c,tl=tl,fixed={"coef_0":0.})
go("page, shape held, init",x,Z,c=c,tl=tl,fixed={"beta":2.},init=[5,2.,0.])
go("page, bad init",x,Z,c=c,tl=tl,init=[5.,.5,-9.])
go("page, windows that end",x,Z,c=c,tl=tl,tr=np.full(4,20.))
go("page, interval",np.array([[1.,1],[1,2],[10,10],[10,10]]),Z,c=[0,2,1,1],tl=tl); go("page, interval without end",np.array([[1.,1],[1,np.inf],[10,10],[10,10]]),Z,c=[0,2,1,1],tl=tl)
go("page, covariate twice",x,np.c_[Z,Z],c=c,tl=tl); go("page, centre",x,Z,c=c,tl=tl,center=True); go("page, Z a list",list(x),[0,0,1,-1],c=c,tl=tl)
r=np.random.default_rng([20461230,3]); n=20; X=6*r.weibull(1.5,n)+.05; e=X*r.uniform(.1,.8,n); Y=r.normal(size=(n,1)); C=(r.random(n)<.3).astype(int); C[0]=0
go("ordinary",X,Y,c=C,tl=e); go("ordinary, a bad init",X,Y,c=C,tl=e,init=[5.,1.5,-50.]); go("ordinary, a bad init, from 0",X,Y,c=C,init=[5.,1.5,-50.])
go("ordinary, bad init, one from 0",X,Y,c=C,tl=np.where(np.arange(n)==3,-np.inf,e),init=[5.,1.5,-50.])
