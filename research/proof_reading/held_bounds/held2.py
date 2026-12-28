import sys,warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
from surpyval.univariate import _direct_lr as D; from surpyval.univariate.regression._likelihood_ratio import lr_search
r=np.random.default_rng(7); n=30; Z=np.column_stack([r.choice([1.,2.,3.],n),r.normal(size=n),r.random(n)]); x=5*r.weibull(1.7,n)/Z[:,0]**.4; e=6; c=(x>5)*1; x=np.minimum(x,5)
def both(l,fit,asks):
    try: M=fit()
    except Exception as E: print("-",l,type(E).__name__,str(E)[:110]); return
    s=lr_search(M,True).solved() is not None; out=[]
    for q in asks:
        def ask(m):
            try: return np.round(np.ravel(m.param_cb(q,method="lr") if isinstance(q,str) else m.cb(q[0],q[1],on=q[2],method="lr")),7)
            except Exception as E: return type(E).__name__+str(E)[:60]
        a=ask(M); k=D._LEAST_CRIT; D._LEAST_CRIT=np.inf; b=ask(fit()); D._LEAST_CRIT=k
        ok=(isinstance(a,str) and a==b) or (not isinstance(a,str) and not isinstance(b,str) and np.allclose(a,b,rtol=2e-6,equal_nan=True)); out.append("same" if ok else (q,a,b))
    print("-",l,"solved" if s else "search",out)
W=sp.WeibullPH; f=lambda **k:(lambda:W.fit(k.pop("x",x) if 0 else x,Z=k.get("Z",Z),c=k.get("c",c),fixed=k.get("fixed")))
cb=([1.,4.],Z[:1],"sf"); lr=np.where(np.arange(n)%2,1,-1)
both("no failure seen, shape held",f(c=lr,fixed={"beta":1.7}),["alpha","coef_0",cb]); both("no failure seen, free",f(c=lr),["alpha","beta","coef_0",cb])
both("no failure, exponential",lambda:sp.ExponentialPH.fit(x,Z=Z,c=lr),["coef_0",cb]); both("only running",lambda:sp.ExponentialPH.fit(x,Z=Z,c=np.ones(n,int)),["coef_0"])
both("all but one held",f(fixed={"alpha":9.,"beta":1.6,"coef_0":.5,"coef_1":0.}),["coef_2",cb]); both("all but beta",f(fixed={"alpha":9.,"coef_0":.5,"coef_1":0.,"coef_2":.1}),["beta",cb])
both("alpha held, far Z",f(Z=Z+100,fixed={"alpha":9.}),["beta","coef_0",cb]); both("alpha held, far, one",lambda:W.fit(x,Z=Z[:,:1]+1e3,c=c,fixed={"alpha":9.}),["beta","coef_0"])
both("asked: a held one",f(fixed={"beta":1.6}),["beta"]); both("two columns alike",f(Z=np.c_[Z[:,0],Z[:,0]*2,Z[:,1]]),["coef_0","coef_1","coef_2",cb]); both("alike, one held",f(Z=np.c_[Z[:,0],Z[:,0]*2,Z[:,1]],fixed={"coef_0":.3}),["coef_1","coef_2",cb])
both("a constant column",f(Z=np.c_[Z[:,0],np.ones(n)]),["alpha","coef_0","coef_1",cb]); both("centred",lambda:W.fit(x,Z=Z,c=c,center=True,fixed={"alpha":3.}),["beta","coef_0",cb]); both("centred beta",lambda:W.fit(x,Z=Z,c=c,center=True,fixed={"beta":1.6}),["alpha","coef_0",cb])
both("Distributional columns turned",lambda:sp.Distributional(sp.Weibull,covariates={"alpha":[2,0]}).fit(x,Z=Z,c=c),["alpha","beta",cb]); both("on the shape only",lambda:sp.Distributional(sp.Weibull,covariates={"beta":[0]}).fit(x,Z=Z,c=c),["alpha",cb])
both("mu by its log",lambda:sp.Distributional(sp.Normal,covariates={"mu":[0]},links={"mu":"log"}).fit(x,Z=Z,c=c),["mu",cb]); both("weights",lambda:W.fit(x,Z=Z,c=c,w=np.arange(1.,n+1)),["alpha",cb])
both("weights alike, n",lambda:W.fit(x,Z=Z,c=c,n=np.full(n,3)),["alpha",cb])
class My(type(sp.Weibull)):
    def Hf(self,x,a,b): return 1.2*super().Hf(x,a,b)
    def hf(self,x,a,b): return 1.2*super().hf(x,a,b)
both("a law of one's own",lambda:sp.PH(My("My")).fit(x,Z=Z,c=c),["alpha",cb])
both("ff",f(fixed={"beta":2.}),[([1e-3,50.],Z[:1]*3,"ff"),([0.,2.],Z[:1],"sf")]); both("tr",lambda:sp.ExponentialPH.fit(x,Z=Z,tr=np.full(n,30.)),["coef_0"])
