import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
def climb(f,v):
    for _ in range(6): r=minimize(f,v,method='Nelder-Mead',options=dict(xatol=1e-10,fatol=1e-13,maxiter=9000,maxfev=9000,adaptive=True)); v=r.x
    e=np.eye(len(v));h=1e-3
    H=np.array([[(f(v+h*(a+b))-f(v+h*(a-b))-f(v-h*(a-b))+f(v-h*(a+b)))/4/h/h for b in e] for a in e]); return r.x,-r.fun,np.linalg.eigvalsh(H).min()
K=5;R=100.;x=R**np.arange(K)
def fe(v):
    w=-np.logaddexp(0,-v[0]);q=-np.logaddexp(0,v[0]); return -np.sum(np.logaddexp(w+v[1]-np.exp(v[1])*x,q+v[2]-np.exp(v[2])*x))
print('Exponentials, ages',x)
for i in range(1,K):
    v,l,m=climb(fe,np.array([np.log(i/(K-i)),np.log(i/x[i-1]),np.log((K-i)/x[-1])])); print(i,'share %.4f rates x age: %.4f %.4f'%(1/(1+np.exp(-v[0])),np.exp(v[1])*x[i-1],np.exp(v[2])*x[-1]),'LL %.6f least curvature %.3g'%(l,m))
y=np.array([[c-.001,c+.001] for c in (0,1,2.3,3.1)]).ravel()   # log ages
def fw(v):
    w=-np.logaddexp(0,-v[0]);q=-np.logaddexp(0,v[0]); g=lambda a,s:(lambda z:-np.log(s)+z-np.exp(z))((y-a)/s)
    return -np.sum(np.logaddexp(w+g(v[1]*1e-3+c0,np.exp(v[2])*1e-3),q+g(v[3],np.exp(v[4]))))
print('Weibulls, log ages',y)
for c0 in (0,1,2.3,3.1):
    o=y[abs(y-c0)>.01]; v,l,m=climb(fw,np.array([np.log(2/6),.3,-.3,o.mean()+.4,np.log(o.std()*.8)])); print(c0,'place %.4f x1e-3 scale %.4f x1e-3'%(v[1],np.exp(v[2])),'other',v[3],np.exp(v[4]),'LL %.6f least curvature %.3g'%(l,m))
