import numpy as np,mpmath as mp
exec(open('bounds.py').read().split("s=0\nwhile")[0].replace("which=sys.argv[1]","which='gf'"))
from scipy.optimize import minimize
from surpyval.univariate.parametric._shape_profile import around
R,rng=data(109); n=R.units; st=climb(G._LAW,R,np.zeros(1),np.ones(1),np.zeros(1)); x=0.6263827440314977; p=1/(1+np.exp(-x)); print('rows',R,'\nN',n)
mp.mp.dps=60
def member(s,rho_u,m0): # density of z with u=s z = rate (y - m0): log-likelihood in mp
    s=mp.mpf(s); P=mp.mpf(p); a,b=P*s,(1-P)*s; lb=mp.loggamma(a)+mp.loggamma(b)-mp.loggamma(s); t=mp.mpf(0)
    z=lambda y:mp.mpf(rho_u)*(mp.mpf(float(y))-mp.mpf(m0))/s
    F=lambda z:mp.betainc(a,b,0,mp.exp(z)/(1+mp.exp(z)),regularized=True)
    for y,k in zip(R.x,R.n_x): w=z(y); t+=k*(a*w-s*mp.log1p(mp.exp(w))-lb+mp.log(mp.mpf(rho_u)/s))
    for y,k in zip(R.r,R.n_r): t+=k*mp.log(1-F(z(y)))
    for y,k in zip(R.l,R.n_l): t+=k*mp.log(F(z(y)))
    for a1,b1,k in zip(R.s,R.e,R.n_i): t+=k*mp.log(F(z(b1))-F(z(a1)))
    return t
def T(v):
    r,m0=np.exp(v[0]),v[1]; lf=lambda z:np.where(z<0,p*z,-(1-p)*z)+np.log(p*(1-p)); LS=lambda z:np.where(z>=0,np.log(p)-(1-p)*z,np.log1p(-(1-p)*np.exp(p*np.minimum(z,0)))); LF=lambda z:np.where(z<=0,np.log(1-p)+p*z,np.log1p(-p*np.exp(-(1-p)*np.maximum(z,0)))); btw=lambda a,b:np.where(a>0,LS(a)+np.log(-np.expm1(LS(b)-LS(a))),LF(b)+np.log(-np.expm1(LF(a)-LF(b))))
    y=lambda q:r*(q-m0); t=np.sum(R.n_x*(lf(y(R.x))+v[0]))+np.sum(R.n_r*LS(y(R.r)))+np.sum(R.n_l*LF(y(R.l)))+np.sum(R.n_i*btw(y(R.s),y(R.e))); return -t if np.isfinite(t) else 1e300
o=min((minimize(T,[1.,q],method='Nelder-Mead',options=dict(xatol=1e-10,fatol=1e-12,maxiter=2000)) for q in np.r_[R.x,R.r,R.l,R.e]),key=lambda o:o.fun); print('T(p) by search',-o.fun,'rate',np.exp(o.x[0]),'place',o.x[1])
rho,a=st.rho,st.a; rows=[]
for s in (.8,.4,.2,.1,.05,.025,.0125,.006,.003,.0015):
    L=F._TwoShapes(s); S=shapes(L,R,np.array([x]),rho,a,3e-4); rho,a=S.rho,S.a; _,_,mean,sd=L._of(np.array([x])); 
    rate=float(rho[0]*sd[0]*s) ; m0=float((a[0]-(-mean[0]/sd[0]) )/rho[0]) if False else None
    # w = rho y - a, z = mean + sd w, u = s z = s sd rho (y - (a - mean/sd)/rho)
    ru=float(s*sd[0]*rho[0]); mm=float((a[0]-mean[0]/sd[0])/rho[0]); v=member(s,ru,mm); best=v
    for d in (1e-1,1e-2,1e-3): # is there a better member at this s?
        for q in range(8): 
            w=member(s,ru*np.exp(d*np.cos(q*np.pi/4)),mm+d*np.sin(q*np.pi/4)); best=max(best,w)
    k=float(F._known(np.array(s),x)); rows.append((s,float(S.high[0]),float(S.high[0])-n*k)); print('s=%g low %.7f high %.7f | member in mp %.7f better nearby %.7f | N c %.6f Phi %.7f'%(s,S.low[0],S.high[0],v,best,n*k,S.high[0]-n*k))
for (s1,_,f1),(s0,_,f0) in zip(rows,rows[1:]): print('  line through s=%g,%g at 0: %.7f'%(s0,s1,f0-(f1-f0)/(s1-s0)*s0))
