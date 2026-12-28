"""solve=True for the ExpoWeibull and the GeneralizedGamma beside a many-start search on likelihoods written here: shp.py FROM TO"""
import sys,time,json,warnings,numpy as np,mpmath as mp,surpyval as sp; from scipy.optimize import minimize; from scipy.special import gammainc,gammaincc,gammaln,log_ndtr
INF=np.inf; mp.mp.dps=40
def case(i):
    r=np.random.default_rng([281228,70,i]); nm=("ExpoWeibull","GeneralizedGamma")[i%2]; m=int(r.choice([4,6,10,20,60,200],p=[.1,.2,.25,.25,.15,.05])); kind=str(r.choice(["x","xr","xl","xi","xril","groups"],p=[.2,.3,.1,.1,.2,.1])); law=int(r.integers(5)); unit=float(10.**r.choice([0,0,0,-6,6]))
    x=[lambda:r.weibull(1.5,m),lambda:np.exp(r.normal(0,.7,m)),lambda:r.gamma(3,1,m),lambda:np.where(r.uniform(size=m)<.3,r.weibull(.6,m)*.2,3*r.weibull(4,m)),lambda:(-np.log1p(-r.uniform(size=m)**(1/.25)))**.4][law]()*10
    x=np.maximum(x,1e-9)
    if r.uniform()<.2: x=np.round(x)+1
    lo,hi=x.copy(),x.copy(); u=r.uniform(size=m)
    if "r" in kind: q=u<.35; lo[q]*=r.uniform(.2,1,q.sum()); hi[q]=INF
    if "l" in kind: q=(u>.85); hi[q]*=r.uniform(1,3,q.sum()); lo[q]=0
    if "i" in kind: q=(u>.45)&(u<.7); lo[q]*=.8; hi[q]*=1.3
    if kind=="groups": e=np.quantile(x,[.15,.4,.65,.9]); k=np.searchsorted(e,x); E=np.r_[0,e,INF]; lo,hi=E[k],E[k+1]
    n=r.integers(1,4,m) if r.uniform()<.4 else np.ones(m,int); w=2.5 if r.uniform()<.15 else None
    if r.uniform()<.08: n=n*1000
    return nm,lo*unit,hi*unit,n,w,dict(i=i,nm=nm,rows=m,kind=kind,law=law,unit=unit,w=w)
def F_EW(t,p):
    a,b,mu=p; z=np.exp(np.minimum(b*(np.log(t)-np.log(a)),700)); l=np.where(z<1,np.log(-np.expm1(-z)),np.log1p(-np.exp(-z))); return z,l
def own(nm,q,lo,hi,n):                              # q unbounded, y in units of the median
    with np.errstate(all="ignore"):
        ex=lo==hi; v=0.
        if nm=="ExpoWeibull":
            la,lb,lm=q; b,mu=np.exp(lb),np.exp(lm)
            def lf(t): z=np.exp(np.minimum(b*(np.log(t)-la),700.)); return mu*np.where(z<1,np.log(-np.expm1(-z)),np.log1p(-np.exp(-z)))
            t=np.log(lo[ex]); z=np.exp(np.minimum(b*(t-la),700.)); v+=np.sum(n[ex]*(lm+lb-la+(b-1)*(t-la)-z+(mu-1)*np.where(z<1,np.log(-np.expm1(-z)),np.log1p(-np.exp(-z)))))
            A,B=lo[~ex],hi[~ex]; fA=np.where(A>0,lf(np.where(A>0,A,1)),-INF); fB=np.where(np.isfinite(B),lf(np.where(np.isfinite(B),B,1)),0.); v+=np.sum(n[~ex]*np.where(np.isneginf(fA),fB,np.where(fB==0,np.log(-np.expm1(fA)),fB+np.log(-np.expm1(fA-fB)))))
        else:
            m,ls,Q=q; s=np.exp(ls); 
            if abs(Q)<1e-4: Q=1e-4
            if abs(Q)>40: return -1e300
            k=Q**-2; W=lambda t:(np.log(t)-m)/s
            w=W(lo[ex]); v+=np.sum(n[ex]*(np.log(abs(Q))+k*np.log(k)-gammaln(k)-ls-np.log(lo[ex])+k*(Q*w-np.exp(np.minimum(Q*w,700)))))
            up=lambda t:np.where(t==0,0.,np.where(np.isinf(t),1.,(lambda g:gammainc(k,g) if Q>0 else gammaincc(k,g))(k*np.exp(np.minimum(Q*W(np.where((t>0)&np.isfinite(t),t,1.)),700)))))
            dn=lambda t:np.where(t==0,1.,np.where(np.isinf(t),0.,(lambda g:gammaincc(k,g) if Q>0 else gammainc(k,g))(k*np.exp(np.minimum(Q*W(np.where((t>0)&np.isfinite(t),t,1.)),700)))))
            A,B=lo[~ex],hi[~ex]; d=np.where(up(A)<.5,up(B)-up(A),dn(A)-dn(B)); v+=np.sum(n[~ex]*np.log(d))
    return v if np.isfinite(v) else -1e300
def exact(nm,p,lo,hi,n):
    p=[mp.mpf(float(v)) for v in p]; s=mp.mpf(0)
    if nm=="ExpoWeibull":
        a,b,mu=p; F=lambda t:mp.mpf(0) if t==0 else mp.mpf(1) if np.isinf(t) else mp.exp(mu*mp.log(-mp.expm1(-(mp.mpf(float(t))/a)**b))); f=lambda t:(lambda z:mp.log(mu)+mp.log(b)-mp.log(a)+(b-1)*mp.log(mp.mpf(float(t))/a)-z+(mu-1)*mp.log(-mp.expm1(-z)))((mp.mpf(float(t))/a)**b)
    else:
        m,sg,Q=p; k=1/Q**2; g=lambda t:k*mp.exp(Q*(mp.log(mp.mpf(float(t)))-m)/sg); F=lambda t:mp.mpf(0) if t==0 else mp.mpf(1) if np.isinf(t) else (mp.gammainc(k,0,g(t),regularized=True) if Q>0 else mp.gammainc(k,g(t),mp.inf,regularized=True)); f=lambda t:mp.log(abs(Q))+k*mp.log(k)-mp.loggamma(k)-mp.log(sg)-mp.log(mp.mpf(float(t)))+k*Q*(mp.log(mp.mpf(float(t)))-m)/sg-g(t)
    for a_,b_,c in zip(lo,hi,n): s+=int(c)*(f(a_) if a_==b_ else mp.log(F(b_)-F(a_)))
    return float(s)
def search(nm,lo,hi,n,r,many=26):
    u=np.exp(np.median(np.log(np.where(lo>0,lo,hi)))); L,H=lo/u,hi/u; J=np.sum(n[lo==hi])*np.log(u); best=(-INF,None); y=np.log(np.where(np.isfinite(H),(L+H)/2,L)); sd=max(np.std(y),.05); g=lambda q:-own(nm,q,L,H,n)
    for j in range(many):
        q=[r.normal(np.mean(y),1.5*sd),r.normal(-np.log(sd)+.2,.8),r.normal(0,2)] if nm=="ExpoWeibull" else [r.normal(np.mean(y),sd),r.normal(np.log(sd),.7),r.normal(0,2.)]
        z=minimize(g,q,method="Nelder-Mead",options=dict(xatol=1e-7,fatol=1e-9,maxiter=1500)); 
        if -z.fun>best[0]+1e-3: z=minimize(g,z.x,method="Nelder-Mead",options=dict(xatol=1e-9,fatol=1e-11,maxiter=3000))
        if -z.fun>best[0]: best=(-z.fun,z.x)
    q=best[1].copy(); p=[u*np.exp(q[0]),np.exp(q[1]),np.exp(q[2])] if nm=="ExpoWeibull" else [q[0]+np.log(u),np.exp(q[1]),q[2]]; return best[0]-J,p
def go(f):
    t=time.time()
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try: m=f(); return m,None,sorted({q.category.__name__+": "+str(q.message)[:240] for q in W}),time.time()-t
        except Exception as e: return None,type(e).__name__+": "+str(e)[:160],[],time.time()-t
if __name__=="__main__":
    warnings.simplefilter("ignore")
    for i in range(int(sys.argv[1]),int(sys.argv[2])):
        nm,lo,hi,n,w,R=case(i); D=getattr(sp,nm); kw=dict(xl=lo,xr=hi,n=n)
        if w: kw["w"]=np.full(len(lo),w)
        m,e,ws,t=go(lambda:D.fit(**kw,solve=True)); s,e2,w2,t2=go(lambda:D.fit(**kw)); R.update(t=t,t2=t2,err=e,err2=e2,warn=ws,warn2=w2)
        c=n*(w or 1.); R["top"],R["at"]=search(nm,lo,hi,c,np.random.default_rng([281228,71,i])) if m or s else (None,None)
        for k,f in(("m",m),("s",s)):
            if f is not None:
                try: v=exact(nm,f.params,lo,hi,n)*(w or 1.) if max(abs(np.r_[f.params[1:]]))<60 else None
                except Exception as E: v=None
                R[k]=dict(p=[float(q) for q in f.params],mx=f.maximum,gap=f.maximum_gap,op=str(f.optimizer),ll=float(-f.neg_ll()),v=v,se=None if f.maximum=="no finite maximum" else (lambda C:None if C is None else np.sqrt(np.diag(np.asarray(C,float))).tolist())(getattr(f,"_covariance",None)))
        print(json.dumps(R,default=float),flush=True)
