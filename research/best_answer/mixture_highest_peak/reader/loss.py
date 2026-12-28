"""Theorem 5's bound on boxes of the size k round a point: is the loss of the second order?"""
import numpy as np
from scipy.optimize import minimize
r=np.random.default_rng(4); y=np.sort(np.log(np.r_[r.weibull(1.5,12)*10,r.weibull(4,12)*30])); N=len(y)
def h(b,c): z=b*y-c; return np.log(b)+z-np.exp(z)
def T(b0,c0,b,c): z=b0*y-c0; x=np.exp(z); return h(b0,c0)+(1/b0+y*(1-x))*(b-b0)-(1-x)*(c-c0)
p1,p2=(1.3,2.0),(4.5,3.2)   # (b,a)
def ell(w,q1,q2): return np.sum(np.log(w*np.exp(h(q1[0],q1[0]*q1[1]))+(1-w)*np.exp(h(q2[0],q2[0]*q2[1]))))
best=max(np.linspace(.001,.999,4000),key=lambda w:ell(w,p1,p2)); from scipy.optimize import brentq
D1=np.exp(h(p1[0],p1[0]*p1[1]));D2=np.exp(h(p2[0],p2[0]*p2[1])); best=brentq(lambda w:np.sum((D1-D2)/(w*D1+(1-w)*D2)),1e-6,1-1e-6,xtol=1e-15)
print("best weight",best,"height",ell(best,p1,p2))
def corners(p,k): return [(b,a*b) for b in (p[0]*np.exp(-k),p[0]*np.exp(k)) for a in (p[1]-k/p[0],p[1]+k/p[0])]
def maxbox(k,w0,w1):
    f=lambda v:-ell(w0+(w1-w0)/(1+np.exp(-v[0])),(p1[0]*np.exp(k*np.sin(v[1])),p1[1]+k/p1[0]*np.sin(v[2])),(p2[0]*np.exp(k*np.sin(v[3])),p2[1]+k/p2[0]*np.sin(v[4])))
    return -min(minimize(f,r.normal(size=5)*2,method="Nelder-Mead",options=dict(maxiter=6000,maxfev=6000,xatol=1e-10,fatol=1e-13)).fun for _ in range(12))
def F(mu,p,k): return max(np.sum(np.exp(T(p[0],p[0]*p[1],b,c))/mu) for b,c in corners(p,k))
print("size | (a), all weights, mu at the middle and the best weights: loss, loss/k, loss/k^2 | (a) with the best mu: loss/k^2 | (b), weights best+-k, mu at the middle: loss/k^2")
import sys
for k in map(float,sys.argv[1:]):
    mu=best*np.exp(h(p1[0],p1[0]*p1[1]))+(1-best)*np.exp(h(p2[0],p2[0]*p2[1]))
    A=np.sum(np.log(mu))-N+max(F(mu,p1,k),F(mu,p2,k)); m=maxbox(k,0,1)
    C=[np.exp(T(p[0],p[0]*p[1],b,c)) for p in (p1,p2) for b,c in corners(p,k)]; g=np.ones(8)/8   # the best mu: a mixture of the corners
    for _ in range(60000): f=g@np.array(C); g=g*(np.array(C)@(1/f))/N
    f=g@np.array(C); D=np.sum(np.log(f))-N+max(c@(1/f) for c in C)
    w0,w1=best-k,min(best+k,1); m2=maxbox(k,w0,w1); B=np.sum(np.log(mu))-N+max(w*F(mu,p1,k)+(1-w)*F(mu,p2,k) for w in (w0,w1))
    print(k,"| %.5f %.4f %.3f | %.3f | %.3f"%(A-m,(A-m)/k,(A-m)/k**2,(D-m)/k**2,(B-m2)/k**2),flush=True)
