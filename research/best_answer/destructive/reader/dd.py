"""Destructive tests on random samples: label, height, parameters, seconds, and the best of my own climbs.  FIRST LAST OUT [own]"""
import sys,json,time,warnings,signal,numpy as np,surpyval as sp; from scipy import stats as st; from scipy.optimize import minimize
from scipy.special import gammaln,gammaincc,gammainc,log_ndtr
from surpyval.degradation import DestructiveDegradation as DD
np.seterr(all="ignore")
DS=dict(Weibull=sp.Weibull,LogLogistic=sp.LogLogistic,Gamma=sp.Gamma,InverseGaussian=sp.InverseGaussian,Normal=sp.Normal,LogNormal=sp.LogNormal)
TR=dict(linear=lambda t:t,log=np.log,sqrt=np.sqrt,reciprocal=lambda t:1/t)
def data(s):
    r=np.random.default_rng([s,2828]); per=int(r.choice([1,2,3,6,12])); T=np.sort(r.choice([1.,2,3,4,6,8,12,16,20],int(r.integers(2,6)),replace=False)); x=np.repeat(T,per); n=len(x)
    if n<4: x=np.repeat(T,3); n=len(x)
    a=60.; end=r.choice([.02,.2,.6,1.,1.6]); m=a*(1+(end-1)*(x-T[0])/(T[-1]-T[0])); sd=r.choice([.03,.12,.35,.8]); y=np.round(m*np.exp(sd*r.normal(size=n)),3); y=np.maximum(y,.001)
    c=np.zeros(n,int); k=s%4
    if k==1: q=np.quantile(y,.3); c[y<q]=-1; y=np.maximum(y,np.round(q,3))
    if k==2: q=np.quantile(y,.75); c[y>q]=1; y=np.minimum(y,np.round(q,3))
    if k==3: w=r.random(n)<.25; c[w]=r.choice([-1,1],w.sum())
    u=float(r.choice([1.,1.,1.,1e-5,1e4,1e7])); y=y*u
    return x,y,c,float(30*u),str(r.choice(list(TR))),list(DS)[int(r.choice([0,0,1,1,2,2,3,3,4,5]))],u
def ownll(d,loc,s,y,c):
    # log density, log sf, log ff
    if d=="Weibull": z=(y/loc)**s; f=np.log(s/loc)+(s-1)*np.log(y/loc)-z; S=-z; F=np.log(-np.expm1(-z))
    elif d=="LogLogistic": w=s*np.log(y/loc); f=np.log(s/y)+w-2*np.logaddexp(0,w); S=-np.logaddexp(0,w); F=-np.logaddexp(0,-w)
    elif d=="Gamma": f=loc*np.log(s)+(loc-1)*np.log(y)-s*y-gammaln(loc); S=np.log(gammaincc(loc,s*y)); F=np.log(gammainc(loc,s*y))
    else:
        f=.5*np.log(s/(2*np.pi*y**3))-s*(y-loc)**2/(2*loc**2*y); q=np.sqrt(s/y); A=log_ndtr(q*(y/loc-1)); B=2*s/loc+log_ndtr(-q*(y/loc+1)); F=np.logaddexp(A,B); S0=log_ndtr(-q*(y/loc-1)); S=S0+np.log(np.maximum(-np.expm1(B-S0),0))
    return np.sum(np.where(c==0,f,np.where(c==1,S,F)))
def best(d,phi,y,c,s,m=None):
    """by the locations at the two ends and sigma, in logs; many starts"""
    g=np.exp(np.mean(np.log(y))); Y=y/g; a,b=phi.min(),phi.max(); w=(phi-a)/(b-a); r=np.random.default_rng([s,5]); add=np.sum(c==0)*np.log(g)
    def f(u):
        u=np.clip(u,-60,60); loc=np.exp(u[0])*(1-w)+np.exp(u[1])*w; sg=np.exp(u[2])
        if d=="Gamma": loc=loc*sg
        v=-ownll(d,loc,sg,Y,c); return v if np.isfinite(v) else 1e10
    B=None
    for k in range(14):
        u=np.array([r.normal()*1.2,r.normal()*1.2,r.uniform(-1,5)])
        for _ in range(2): q=minimize(f,u,method="Nelder-Mead",options=dict(maxiter=3000,maxfev=3000,xatol=1e-9,fatol=1e-11)); u=q.x
        if B is None or q.fun<B.fun: B=q
    return -B.fun-add,B.x.tolist()
def _l(*a): raise TimeoutError()
if __name__=="__main__":
    signal.signal(signal.SIGALRM,_l); out=open(sys.argv[3],"w")
    for s in range(int(sys.argv[1]),int(sys.argv[2])):
        x,y,c,th,tr,d,u=data(s); t0=time.time(); signal.alarm(60)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try: m=DD.fit(x,y,th,c=c,distribution=DS[d],transform=tr); t1=time.time()-t0; o=[m.maximum,-float(m.neg_ll()),[*map(float,m.beta),float(m.sigma)],np.asarray(m.sf([1,5,10,25,60.]),float).tolist(),np.ravel(m.qf([.1,.5])).tolist()]
            except Exception as e: t1=time.time()-t0; o=[type(e).__name__,str(e)[:200]]
        signal.alarm(0); 
        if len(sys.argv)>4 and d in list(DS)[:4]:
            try: signal.alarm(120); own=best(d,TR[tr](x),y,c,s)
            except Exception as e: own=[None,type(e).__name__]
            signal.alarm(0)
        else: own=None
        print(json.dumps([s,d,tr,u,int(s%4),o,[str(q.message)[:200] for q in w],round(t1,3),own]),file=out,flush=True)
