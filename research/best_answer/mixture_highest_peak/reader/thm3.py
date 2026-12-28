"""Theorem 3 on a made law: Q negative -> no mixture near is higher; Q positive -> one is."""
import numpy as np; from scipy.optimize import minimize; r=np.random.default_rng(5); sg=[0,0]; bad=0
for s in range(400):
    k=r.integers(3); N=int(r.choice([6,20,300])); y=np.log(r.weibull(1,N)) if k else np.log(-np.log1p(-(np.arange(N)+.5)/N)); 
    if k==2: y=np.clip(y,-r.uniform(.5,4),None)
    f=lambda v:-np.sum(v[0]+np.exp(v[0])*y-v[1]-np.exp(np.exp(v[0])*y-v[1])); v=minimize(f,[0,0],tol=1e-12).x; b,c=np.exp(v[0]),v[1]
    def h(b,c): z=b*y-c; return np.log(b)+z-np.exp(z)
    x=np.exp(b*y-c); g=np.array([1/b+y*(1-x),-(1-x)]); Q=g@g.T+np.array([[np.sum(-1/b**2-y*y*x),np.sum(y*x)],[np.sum(y*x),-np.sum(x)]]); e,V=np.linalg.eigh(Q)
    w=r.uniform(.1,.9); l0=np.sum(h(b,c)); best=-9
    for t in np.linspace(0,np.pi,41): 
        d=3e-3*(V[:,1]*np.cos(t)*1+V[:,0]*np.sin(t)); best=max(best,np.sum(np.log(w*np.exp(h(b+(1-w)*d[0],c+(1-w)*d[1]))+(1-w)*np.exp(h(b-w*d[0],c-w*d[1]))))-l0)
    sg[int(e[1]>0)]+=1; bad+=(e[1]>1e-2*N)and best<=0 or e[1]<-1e-2*N and best>0
print("Q with both below 0, or one above:",sg,"against the theorem:",bad)
