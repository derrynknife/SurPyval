"""The changed labels: the best member at each mu (my own likelihood) beside the Frechet limit, F = exp(-exp(-(log x - m)/s))."""
import numpy as np; from scipy.optimize import minimize
np.seterr(all="ignore")
def rows(s):
    if s=="test": return np.array([21.71,21.06,11.2,6.58,8.08,12.15,7.34,9.07,5.76,19.03,17.66,17.81,3.21,10.83,13.81,10.8,23.05,3.14,11.23,19.88,10.44,13.02,9.02,3.6])[:,None]*[1,1],np.array([1,-1,-1,-1]*6)
    r=np.random.default_rng([s,2404]); n=int(r.choice([4,8,12,24])); x=np.round((r.weibull(r.choice([.7,2,4]),n)+r.choice([0,1]))*10.**r.integers(-2,3),4)+1e-4; c=np.array([r.choice([-1,0,1,2],p=[(.7,.0,.3,0),(.25,.25,.25,.25),(.6,.2,.2,0),(.1,.6,.3,0)][s%4]) for _ in x]); return np.c_[x,np.where(c==2,x*1.6,x)],c
def nll(m,s,k,L,c):
    # y=(log x-m)/s; -log F = H.  Member with mu: F=(1-exp(-w))^mu, w=mu-scaled: w = log(mu)+... exact: b=1/(s*log mu)
    def H(l):   # -log F
        y=(l-m)/s
        if k is None: return np.exp(-y)
        w=lam*np.exp(y/lam)              # (x/a)^b with b=1/(s lam), mu=exp(lam)-like, centred so H->exp(-y)
        return -np.exp(lam)*np.log1p(-np.exp(-w))
    lam=k; h0,h1=H(L[:,0]),H(L[:,1]); 
    if k is None: ld=-(L[:,0]-m)/s-np.log(s)-h0
    else:
        y=(L[:,0]-m)/s; w=lam*np.exp(y/lam); ld=lam+(np.exp(lam)-1)*np.log1p(-np.exp(-w))-w+y/lam-np.log(s)   # density in log x
    v=np.where(c==0,ld,np.where(c==-1,-h0,np.where(c==1,np.log(-np.expm1(-h0)),-h1+np.log(-np.expm1(-(h0-h1))))))
    t=-v.sum(); return t if np.isfinite(t) else 1e10
for s in (10,120,230,254,296,474,620,"test"):
    X,c=rows(s); L=np.log(X); a,d=L.mean(),L.std()+.1; e=float(L[c==0,0].sum()); out=[]
    for k in (.7,1.5,3,6,12,25,40,80,200,500,None):
        z=min((minimize(lambda u:nll(u[0],np.exp(u[1]),k,L,c),[a+i*d,np.log(d)+j],method="Nelder-Mead",options=dict(xatol=1e-10,fatol=1e-12,maxiter=4000)) for i in(-2,-.5,1) for j in(-2,-.5,1)),key=lambda q:q.fun); out.append(round(z.fun+e,6))
    print(s,dict(zip(("0.7","1.5","3","6","12","25","40","80","200","500","Frechet"),out)))
