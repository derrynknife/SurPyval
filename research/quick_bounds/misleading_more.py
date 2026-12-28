"""Three and four dimensions: ends against a search from 300 places."""
import sys,numpy as np, time
from scipy.optimize import minimize
from surpyval.univariate.regression._likelihood_ratio import LikelihoodRegion
from surpyval._likelihood_ratio import quick
from surpyval._likelihood_ratio.quick import extreme, own_state, NotQuick
c=3.841458820694124
def hess(f,k):
    h=1e-4;E=np.eye(k)*h
    return np.array([[ (f(a+b)-f(a-b)-f(b-a)+f(-a-b))/(4*h*h) for b in E] for a in E])
rng=np.random.default_rng(int(sys.argv[1])); tot=ans=wrong=0; W=[]; calls=[0]
for trial in range(int(sys.argv[2])):
    k=3+trial%2; A=rng.normal(size=(k,k))*.35*rng.uniform(0,1.3); A=A+A.T; B=rng.normal(size=k)*.3*rng.uniform(0,1.5); Q=np.linalg.qr(rng.normal(size=(k,k)))[0]
    def F(t):
        calls[0]+=1
        y=Q@np.asarray(t,float); y=y.copy(); q=y[0]
        y[1]=y[1]-A[0,1]*q*q; y[2]=y[2]-A[1,2]*y[0]*y[1]
        return .5*float(y@y)*(1+.3*np.tanh(B@y))
    d=rng.normal(size=k); d/=np.linalg.norm(d); C=rng.normal(size=(k,k))*.12; C=C+C.T
    psi=lambda t:float(d@t+t@C@t)
    cov=np.linalg.inv(hess(F,k))
    R=LikelihoodRegion(F,np.zeros(k),list("abcdef")[:k],[(None,None)]*k,set(),cov)
    for way in(-1.,1.):
        tot+=1; calls[0]=0
        try:
            with own_state(R): v,_=extreme(R,psi,list(range(k)),c,way)
        except NotQuick: continue
        ans+=1; best=-np.inf
        for _ in range(40):
            e=rng.normal(size=k); e=2.2*e/np.linalg.norm(e)
            r=minimize(lambda t:-way*psi(t),e,constraints={"type":"ineq","fun":lambda t:c/2-F(t)},method="SLSQP",options=dict(maxiter=60,ftol=1e-9))
            if F(r.x)<=c/2*(1+1e-6): best=max(best,-r.fun)
        if best-way*v>1e-3: wrong+=1; W.append((round(best-way*v,3),trial,way))
print("sides",tot,"answered",ans,"short",wrong,sorted(W,reverse=True)[:8])
