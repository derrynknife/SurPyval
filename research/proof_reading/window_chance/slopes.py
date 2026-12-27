"""Values, slopes and second derivatives of Weibull and LogLogistic functions about the ratio 1e-100, against mpmath."""
import sys; sys.path.append(sys.argv[1])
import mpmath as mp,numpy as np,surpyval as sp,warnings; warnings.simplefilter("ignore"); mp.mp.dps=60
from autograd import grad,hessian,jacobian; from surpyval.univariate.parametric.distributions import _stable as S
H={"Weibull":lambda x,a,b:(x/a)**b,"LogLogistic":lambda x,a,b:mp.log1p((x/a)**b)}
r=np.random.default_rng(20461260); W={}
for k in range(160):
    n=["Weibull","LogLogistic"][k%2]; D=getattr(sp,n); a=float(10**r.uniform(-20,25)); b=float(r.choice([.01,.05,.1,.5,1.,2.])); e=[-99.9,-100.1,-101,-150,-200,-100+1e-9,-60,-30][k%8]; x=a*10**e
    if not x>1e-300: continue
    p=np.array([a,b]); A,B=mp.mpf(a),mp.mpf(b); X=mp.mpf(x); h=H[n]
    for f,ex in (("Hf",lambda u,v:h(X,u,v)),("log_df",lambda u,v:mp.log(mp.diff(lambda z:h(z,u,v),X))-h(X,u,v)) if False else ("Hf",lambda u,v:h(X,u,v))):
        F=lambda q:getattr(D,f)(np.array([x]),q[0],q[1])[0]
        got=[float(F(p)),*grad(F)(p),*hessian(F)(p).ravel()]
        # exact by hand: H=g(z), z=(x/a)^b
        z=(X/A)**B; L=mp.log(X/A); g1,g2=(1,0) if n=="Weibull" else (1/(1+z),-1/(1+z)**2); za,zb=-B*z/A,z*L; zaa=B*(B+1)*z/A**2; zab=-z/A-B*z*L/A; zbb=z*L*L
        ref=[h(X,A,B),g1*za,g1*zb,g1*zaa+g2*za*za,g1*zab+g2*za*zb,g1*zab+g2*za*zb,g1*zbb+g2*zb*zb]
        err=max(float(abs((mp.mpf(float(u))-v)/v)) if v!=0 and abs(v)>1e-290 and abs(v)<1e290 else 0. for u,v in zip(got,ref)); key=(n,"below" if e<-100 else "above","scale<1e10" if a<1e10 else "scale up to 1e25"); W[key]=max(W.get(key,0),err)
[print(k,"%.1e"%v) for k,v in sorted(W.items())]
print("-- shapes of the slopes")
xs=np.array([1e-140,1e-120,1.,2.]); sc=np.array([3.,4.,5.,6.])
for tag,f,p in (("in scale, x array",lambda s:np.sum(1.*0) if False else S.ratio_power(xs,s,.1).sum(),3.),("in scales by row",lambda s:S.ratio_power(xs,s,.1).sum(),sc),("in a scalar x, scales by row",lambda x:S.ratio_power(x,sc,.1).sum(),1e-140),("in x",lambda x:S.ratio_power(x,3.,.1).sum(),xs),("in powers by row, scalar x",lambda q:S.ratio_power(1e-140,3.,q).sum(),np.array([.1,.2])),("log_ratio in a scalar x, scales by row",lambda x:S.log_ratio(x,sc).sum(),1e-140),("log_ratio in scales by row",lambda s:S.log_ratio(xs,s).sum(),sc),("old path, scalar x, scales by row",lambda x:S.ratio_power(x,sc,.1).sum(),1e-3)):
    try:
        g=np.asarray(grad(f)(p)); ex={"in scale, x array":np.sum(-.1*(xs/3.)**.1/3.),"in scales by row":-.1*(xs/sc)**.1/sc,"in a scalar x, scales by row":np.sum(.1*(1e-140/sc)**.1/1e-140),"in x":.1*(xs/3.)**.1/xs,"in powers by row, scalar x":(1e-140/3)**np.array([.1,.2])*np.log(1e-140/3),"log_ratio in a scalar x, scales by row":4/1e-140,"log_ratio in scales by row":-1/sc,"old path, scalar x, scales by row":np.sum(.1*(1e-3/sc)**.1/1e-3)}[tag]
        print(tag,"ok" if g.shape==np.shape(ex) and np.allclose(g,ex,rtol=1e-9) else f"WRONG {g} {ex}")
    except Exception as err: print(tag,type(err).__name__,str(err)[:120])
