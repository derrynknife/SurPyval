"""Large groups that are alike: the exact profile in the rate (gamma; Stirling-safe) against what the fit says."""
import sys,numpy as np,warnings,surpyval as sp
from scipy.special import gammaln
from scipy.optimize import minimize_scalar
def lgr(D,a):  # log Gamma(D+a)-log Gamma(a)-D log(a), stable
    if a<1e5: return gammaln(D+a)-gammaln(a)-D*np.log(a)
    s=lambda z:(z-.5)*0+1/(12*z); y=D/a
    return (D+a-.5)*np.log1p(y)-D+s(D+a)-s(a)
def ll(lam,la,D,X,E):
    a=np.exp(la); H,A=lam*X,lam*E
    return float(np.sum(D*np.log(lam)+lgr(D,a)-D*np.log1p(H/a)-a*np.log((a+H)/(a+A))) if a<1e3 else np.sum(D*np.log(lam)+lgr(D,a)-D*np.log1p(H/a)-a*np.log1p((H-A)/(a+A))))
def pro(lam,D,X,E):
    g=np.linspace(-5,40,181); v=np.array([ll(lam,q,D,X,E) for q in g]); k=int(v.argmax()); r=minimize_scalar(lambda q:-ll(lam,q,D,X,E),bounds=(g[max(k-1,0)],g[min(k+1,180)]),method="bounded",options=dict(xatol=1e-9)); return max(v[k],-r.fun),np.exp(-(r.x if -r.fun>v[k] else g[k]))
for s in range(int(sys.argv[1]),int(sys.argv[2])):
    r=np.random.default_rng([9004,s]); G=[8,8,20,5][s%4]; N=[15000,30000,12000,20000][s%4]; g=np.repeat(np.arange(G),N); x=10+r.exponential(1,G*N)/.1
    D=np.full(G,float(N)); X=np.bincount(g,x); E=np.full(G,10.*N); L=np.geomspace(.02,1e7,60); p=[pro(l,D,X,E) for l in L]; v=np.array([a for a,_ in p]); k=int(v.argmax())
    b=minimize_scalar(lambda q:-pro(np.exp(q),D,X,E)[0],bounds=(np.log(.05),np.log(.3)),method="bounded"); low=(-b.fun,np.exp(b.x),pro(np.exp(b.x),D,X,E)[1])
    with warnings.catch_warnings(record=True) as W: warnings.simplefilter("always"); m=sp.ExponentialFrailty.fit(x,groups=g,tl=10.)
    said=any("No finite" in str(w.message) for w in W)
    print(s,G,N,"exact: best near the truth %.4f at rate %.4f theta %.2g; at rate 1e7 %.4f"%(low[0],low[1],low[2],v[-1]),"grid best rate %.3g"%L[k],"| fit rate %.4g theta %.2g ll %.4f"%(m.params[0],m.params[1],-m._neg_ll),m.maximum,"SAYS RAN OFF" if said else "", "FALSE ALARM" if said and abs(m.params[0]-low[1])<.02 else "",flush=True)
