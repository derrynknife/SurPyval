import copy,warnings,time,numpy as np,surpyval as sp,mpmath as mp; warnings.simplefilter("ignore"); mp.mp.dps=60
from surpyval.univariate.parametric import _bootstrap as B; real=B._solved_together
def data(s):
    r=np.random.default_rng([140,s]); nm=("Weibull","Gumbel","GumbelLEV","Gompertz")[(s//4)%4]; n=int(r.choice([2,3,4,6,12,30,80])); U=float(10.**r.choice([0,0,0,-9,9,-150,150])); x=10*r.weibull(r.choice([.3,1.5,8]),n); kind=int(r.integers(5))
    if kind==0: x=np.round(x,0)+1
    if kind==1: x=5+x*1e-7
    if kind==2: x[:n//2]=x[0]
    c=(r.random(n)<r.choice([0,.3,.8])).astype(int); c[0]=0; tl=np.where(r.random(n)<r.choice([0,0,.5,1]),x*r.random(n),0.); cnt=r.integers(1,4,n) if r.random()<.3 else np.ones(n,int)
    if r.random()<.1: x=np.r_[0.,x]; c=np.r_[1,c]; tl=np.r_[0.,tl]; cnt=np.r_[1,cnt]
    return nm,x*U,c,tl*U,cnt
def slope(b,x,c,tl,n):  # the slope of the profile in b, 60 digits
    b=mp.mpf(float(b)); X=[mp.mpf(float(v)) for v in x]; T=[mp.mpf(float(v)) for v in tl]; r=sum(int(k) for k,q in zip(n,c) if q==0)
    A=sum(int(k)*(v**b-(t**b if t>0 else 0)) for k,v,t in zip(n,X,T)); D=sum(int(k)*(v**b*mp.log(v)-(t**b*mp.log(t) if t>0 else 0)) for k,v,t in zip(n,X,T) if v>0)
    return r/b+sum(int(k)*mp.log(v) for k,v,q in zip(n,X,c) if q==0)-r*D/A
for s in (32,194,113):
    nm,x,c,tl,cnt=data(s); m=sp.Weibull.fit(x,c=c,n=cnt,tl=tl) if tl.any() else sp.Weibull.fit(x,c=c,n=cnt); o=[]
    for h in(real,lambda *a:None): B._solved_together=h; o.append(copy.deepcopy(m).bootstrap(40,random_state=s%7))
    a,b=o; d=np.abs(a.params/b.params-1).max(1); rows=B._rows(m)
    for i in np.argsort(-np.nan_to_num(d))[:3]:
        k=b.models[i].data; k=k if isinstance(k,dict) else vars(k); X=np.asarray(k["x"],float); X=X if X.ndim==1 else X[:,0]; t=np.asarray(k["t"],float)[:,0]; t=np.where(np.isfinite(t),t,0)
        f=lambda q:slope(q,X,k["c"],t,k["n"]); lo,hi=float(a.params[i][1])*.99,float(a.params[i][1])*1.01; 
        for _ in range(90):
            g=(mp.mpf(lo)+hi)/2; lo,hi=(g,hi) if f(g)>0 else (lo,g)
        print(s,i,"together",a.params[i],"one by one",b.params[i],b.models[i].optimizer,b.models[i].maximum,"right shape",mp.nstr(g,15))
# median of the failures far from a resample's own ages
for nm,x in (("Gumbel",[1,1.1,1.2,1.35,1e12,1e12+1,1e12+2,1e12+3,1e12+5]),("Weibull",[1,1.1,1.2,1.35,1e12,1e12+1,1e12+2,1e12+3,1e12+5]),("Gumbel",[1,1.1,1.2,1.35,1e6,1e6+1,1e6+2,1e6+3,1e6+5]),("Gompertz",[1,1.1,1.2,1.35,1e6,1e6+1,1e6+2,1e6+3,1e6+5])):
    from surpyval.univariate.parametric.fitters.direct_shape import solve_many
    x=np.array(x); n=len(x); N=np.array([[3,2,3,1]+[0]*(n-4),[0]*4+[2,1,1,2,3]]); D=getattr(sp,nm); g=solve_many(D,x,np.zeros(n,int),N,np.tile([-np.inf,np.inf],(n,1)))
    for i in(0,1): h=D.fit(x[N[i]>0],n=N[i][N[i]>0]); print(nm,"%g"%x.max(),"resample",i,"together",g[i],"alone",h.params,h.optimizer,"rel",np.abs(g[i]/h.params-1).max())
for n in(40,1000,100000):
    r=np.random.default_rng(3); x=10*r.weibull(1.5,n); m=sp.Weibull.fit(x,c=(x>15).astype(int)); w=[]
    for h in(real,lambda *a:None):
        B._solved_together=h; t=time.time(); copy.deepcopy(m).bootstrap(60,random_state=1); w.append(time.time()-t)
    print("n",n,"60 refits: together %.3f one by one %.3f s"%tuple(w))
