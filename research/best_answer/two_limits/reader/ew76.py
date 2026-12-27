"""Seed 76: ExpoWeibull with lfp.  F=(1-exp(-(x/A)^B))^M; as B rises with B*M=k: (x/A)^k below A, 1 above."""
import numpy as np; from scipy.optimize import minimize
np.seterr(all="ignore"); s=76
r=np.random.default_rng([s,2400]); m=int(r.choice([8,20,60])); p=r.choice([1,1,.6]); T=r.weibull(r.choice([.7,1.5,3]),m)*10+r.choice([0,5]); T[r.random(m)>p]=np.inf; end=r.uniform(6,25); x=np.minimum(T,end); c=T>end
print(m,"units",(~c).sum(),"failed, end",end,"largest failure",x[~c].max()); f=x[~c]; n1=c.sum()
def nll(A,B,k,q):
    M=k/B; h=B*np.log(f/A); w=np.exp(h); lG=np.where(h<-30,h,np.log(-np.expm1(-w)))
    lf=np.log(M)+(M-1)*lG-w+np.log(B)-np.log(A)+(B-1)*np.log(f/A)
    G=np.exp(M*np.log(-np.expm1(-np.exp(min(B*np.log(end/A),700)))))
    v=-(lf.sum()+len(f)*np.log(q)+(n1*np.log1p(-q*G) if n1 else 0)); return v if np.isfinite(v) else 1e10
ex=lambda t:1/(1+np.exp(-t))
A0=f.max(); k0=len(f)/np.sum(np.log(A0/f)); q0=len(f)/m
lim=lambda A,q:-(len(f)*(np.log(len(f)/np.sum(np.log(A/f))))-len(f)*0+np.sum((len(f)/np.sum(np.log(A/f))-1)*np.log(f)-len(f)/np.sum(np.log(A/f))*np.log(A))+len(f)*np.log(q)+(n1*np.log1p(-q) if n1 else 0))
print("limit law, A at the largest failure from above: nll",lim(A0*(1+1e-13),q0 if n1 else 1.),"k",k0)
for B in (.3,1,2,4,8,16,32,64,128,300,1e3,1e4,1e5,1e6,1e8):
    b=min((minimize(lambda u:nll(np.exp(u[0]),B,np.exp(u[1]),ex(u[2])),[np.log(a),kk,t],method="Nelder-Mead",options=dict(xatol=1e-11,fatol=1e-12,maxiter=9000,maxfev=9000)) for a in(A0*.8,A0*.98,A0,A0*1.3,A0*4) for kk in(-1,0,1.5) for t in(0,3,20)),key=lambda z:z.fun)
    print(B,b.fun,np.exp(b.x[:2]),ex(b.x[2]))
