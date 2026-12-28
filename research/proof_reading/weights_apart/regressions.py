"""The direct Weibull regressions with weights that differ: against this
script's own weighted likelihood, whole weights as counts, and a climb."""
import sys,time,warnings,collections,numpy as np,surpyval as sp
from scipy.optimize import minimize
warnings.simplefilter("ignore"); rng=np.random.default_rng([20261228,99]); end=time.time()+float(sys.argv[1])
cnt=collections.Counter(); bad=[]; k=0; big=[0,0,0]
def nll(th,kind,x,hi,c,Z,W):
    b=np.exp(th[1]); e=Z@th[2:]; la=th[0]
    f=lambda y:b*(np.log(y)-la)+(e if kind=="PH" else b*e)
    r=f(x); v=np.where(c==0,th[1]-np.log(x)+r-np.exp(r),-np.exp(r))
    r2=f(hi); i=c==2; l=c==-1
    with np.errstate(all="ignore"):
        v=np.where(i,-np.exp(r)+np.log(-np.expm1(np.exp(r)-np.exp(r2))),v); v=np.where(l,np.log(-np.expm1(-np.exp(r))),v)
    return -float(W@v)
while time.time()<end:
    k+=1; m=int(rng.integers(6,40)); q=int(rng.integers(1,4)); Z=rng.normal(size=(m,q))
    if rng.random()<.4: Z[:,0]=(Z[:,0]>0)
    x=np.round(rng.weibull(2,m)*10*np.exp(-Z[:,0]*.4)+.1,2); c=rng.choice([0,0,0,1,1,2,-1],m); 
    if rng.random()<.5: c=np.where(c>0,1,0)
    hi=np.where(c==2,x*1.4,x); n=rng.integers(1,4,m); whole=rng.random()<.4
    w=rng.integers(1,6,m).astype(float) if whole else 3e2*np.exp(rng.normal(0,rng.choice([.3,1,2]),m))
    X=np.column_stack([x,hi]) if (c==2).any() else x
    kind=str(rng.choice(["PH","AFT"])); F=getattr(sp,"Weibull"+kind)
    try: M=F.fit(X,Z,c=c,n=n,w=w)
    except Exception as e: cnt["refused "+type(e).__name__]+=1; continue
    o=M.optimizer; cnt[(str(o),str(M.maximum))]+=1
    if o!="direct": continue
    p=np.asarray(M.params); W=n*w; th=np.r_[np.log(p[0]),np.log(p[1]),p[2:]]; a=nll(th,kind,x,hi,c,Z,W); s=W.sum()/n.sum()
    if abs(a-M.neg_ll())>1e-7*max(abs(a),W.sum()): bad.append((k,"value",a,float(M.neg_ll())))
    g=np.array([(nll(th+h,kind,x,hi,c,Z,W)-nll(th-h,kind,x,hi,c,Z,W))/2e-5 for h in 1e-5*np.eye(len(th))])
    if np.max(np.abs(g))>1e-3*W.sum()*max(1,np.max(np.abs(Z))): bad.append((k,"slope",g.tolist()))
    r=minimize(nll,th,(kind,x,hi,c,Z,W),method="Nelder-Mead",options=dict(maxiter=800,fatol=1e-10*W.sum(),xatol=1e-10))
    up=a-r.fun
    if up>max(1e-8*W.sum(),(M.maximum_gap or 0)*1.01+1e-9*W.sum()): bad.append((k,"higher",up,M.maximum_gap))
    if whole:
        B=F.fit(X,Z,c=c,n=(n*w).astype(int)); 
        if np.max(np.abs(B.params-p)/np.abs(p))>1e-7: bad.append((k,"counts",B.params.tolist(),p.tolist()))
    M2=F.fit(X,Z,c=c,n=n,w=w*7); 
    if not np.allclose(M2.covariance(),M.covariance(),rtol=1e-6): bad.append((k,"cov moves with the size of w"))
    # own sandwich
    d=len(th); E=np.eye(d)
    def rowg(i):
        W1=np.zeros(m); W1[i]=1.; return np.array([(nll(th+1e-5*h,kind,x,hi,c,Z,W1)-nll(th-1e-5*h,kind,x,hi,c,Z,W1))/2e-5 for h in E])
    S=np.array([rowg(i) for i in range(m)]); h=1e-4
    H=np.array([[ (nll(th+h*(E[i]+E[j]),kind,x,hi,c,Z,W)-nll(th+h*(E[i]-E[j]),kind,x,hi,c,Z,W)-nll(th-h*(E[i]-E[j]),kind,x,hi,c,Z,W)+nll(th-h*(E[i]+E[j]),kind,x,hi,c,Z,W))/(4*h*h) for j in range(d)] for i in range(d)])
    J=np.diag(np.r_[p[0],p[1],np.ones(d-2)]); V=np.linalg.inv(H); V=J@V@((S.T*(n*w**2))@S)@V@J; C=np.asarray(M.covariance())
    sd=np.sqrt(np.diag(V)); 
    if not np.max(np.abs(C-V)/np.outer(sd,sd))<1e-2: bad.append((k,"sandwich",float(np.max(np.abs(C-V)/np.outer(sd,sd))),m,q))
print(sp.__file__,k,dict(cnt),len(bad),collections.Counter(b[1] for b in bad)); [print(b) for b in bad[:8]]
for name in("CoxLewis","CrowAMSAA","HPP","Duane","GeneralizedRenewal","ParametricCompetingRisks","MixtureModel"):
    o=getattr(sp,name,None)
    if o is None: print(name,"-"); continue
    try:
        o=o(sp.Weibull) if name=="MixtureModel" else o
        kw=dict(e=[1,1,2,2]) if "Compet" in name else {}
        o.fit([1.,2,3,4],w=[1,2,1,1],**kw); print(name,"TOOK w")
    except Exception as e: print(name,type(e).__name__,str(e)[:80])
d=sp.SurpyvalData([1.4,5.5,5.9,3],c=[1,0,0,0],w=[2.,1,3,1]); 
for lab,f in(("mixture",lambda:sp.MixtureModel(sp.Weibull,m=2).fit(d)),("mixture2",lambda:sp.MixtureModel().fit(d)),("risks",lambda:sp.ParametricCompetingRisks.fit(d,e=[None,1,2,1])),("best",lambda:sp.fit_best(d)),("bayes",lambda:sp.Weibull.fit_bayes(d))):
    try: print(lab,"took it:",f())
    except Exception as e: print(lab,type(e).__name__,str(e)[:110])
m=sp.Weibull.fit(d)
import inspect
for f in("cb",): print(inspect.signature(getattr(m,f)))
print(m.cb([3.,5.],method="bootstrap"), sp.Weibull.fit(d,fixed={"beta":2.}).params)
