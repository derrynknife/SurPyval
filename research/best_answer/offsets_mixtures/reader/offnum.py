"""Numbers beside the hand reading of offsets_mixtures.rst (they prove nothing)."""
import numpy as np, mpmath as mp; from scipy.optimize import minimize; from scipy.special import log_ndtr
# 1. Theorem 2(b), every unit entered late: the likelihood is level in the offset before the first entry
x=np.array([5.,7,9,14,20]); l=np.array([1.,2,3,2,1])
L=lambda g,b: len(x)*np.log(b)-b*np.sum(x-np.maximum(l,g)); 
for g in (-50,0,.9,3,5): b=len(x)/np.sum(x-np.maximum(l,g)); print("offset",g,"best",round(L(g,b),6),"rate",round(b,5))
b=len(x)/np.sum(x-l); r=np.random.default_rng([1,2406]); print("highest within 0.05 of (offset 0, its best rate) less the value there:",max(L(u,v) for u,v in zip(r.uniform(-.05,.05,20000),b+r.uniform(-.05,.05,20000)))-L(0,b))
# 2. Gamma with an offset next to s=0: the series of Lambda(tau) = l(1/tau)/tau in tau has no radius
mp.mp.dps=30; c=[mp.mpf(1)/2]+[mp.bernoulli(2*n)/(2*n) for n in range(1,40)]; print("ratios of the terms of Lambda's series (coefficients of tau^(2n-1)):",[round(float(abs(c[n+1]/c[n])),1) for n in (1,3,6,12,20,35)])
# 3. InverseGaussian: is log S concave in (a,b)=(sqrt lam, sqrt lam/mu)? second differences
def lS(a,b,t): 
    u=a/np.sqrt(t); v=b*np.sqrt(t); A=log_ndtr(u-v); B=2*a*b+log_ndtr(-u-v); return A+np.log1p(-np.exp(B-A))
mp.mp.dps=60
def LS(a,b): f=lambda z: mp.erfc(-z/mp.sqrt(2))/2; return mp.log(f(a-b)-mp.exp(2*a*b)*f(-a-b))
worst=(-9,);
for _ in range(1500):
    a,b=np.exp(r.uniform(-4,3,2)); h=mp.mpf(10)**-12; f=LS; a,b=mp.mpf(a),mp.mpf(b)
    faa=(f(a+h,b)-2*f(a,b)+f(a-h,b))/h**2; fbb=(f(a,b+h)-2*f(a,b)+f(a,b-h))/h**2; fab=(f(a+h,b+h)-f(a+h,b-h)-f(a-h,b+h)+f(a-h,b-h))/(4*h*h)
    top=(faa+fbb)/2+mp.sqrt(((faa-fbb)/2)**2+fab**2); worst=max(worst,(float(top),float(a),float(b)))
print("largest second derivative of log S of an InverseGaussian in (a, b), at",worst)
# 4. two peaks on failures alone
for name,ages,n,at in (("Weibull",[10,11,17.6,21.6],[1,66,93,45],[-5,0.0022,5,9,9.92,9.98]),("LogLogistic",[10,11,33.3,64.3],[1,66,138,21],[-400,-80.9,-20,5,9.5,9.988,9.9995])):
    X,N=np.array(ages,float),np.array(n,float)
    def P(g):
        w=np.log(X-g)
        def f(u): z=u[0]+np.exp(u[1])*(w-w.mean()); return -np.sum(N*(u[1]+z-(np.exp(z) if name=="Weibull" else 2*np.log1p(np.exp(z)))-w))
        return -min(minimize(f,[0,s],method="Nelder-Mead",options=dict(xatol=1e-11,fatol=1e-11,maxiter=4000)).fun for s in(0,2,4))
    print(name,[(g,round(P(g),6)) for g in at])
