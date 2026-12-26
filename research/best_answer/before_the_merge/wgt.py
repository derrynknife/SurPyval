import warnings,numpy as np,surpyval as sp
from scipy.optimize import minimize
warnings.simplefilter('ignore')
C=0
for s in range(14):
    r=np.random.default_rng([88,s]); n=int(r.choice([30,60])); x=np.round(10*r.gamma(3,size=n),2)+.01; w=r.uniform(.1,3,n)
    for k in (1,1e4,1e-3):
        try: m=sp.GeneralizedGamma.fit(x,w=w*k)
        except Exception as e: print(s,k,type(e).__name__); continue
        ll=lambda p:-np.sum(w*k*m.dist.log_df(x,*[p[0],np.exp(p[1]),p[2]])) if abs(p[2])<50 else 1e300
        p=m.params; b=min((minimize(ll,[p[0]+a,np.log(p[1])+c,q],method='Nelder-Mead',options=dict(xatol=1e-10,fatol=1e-12,maxiter=4000)).fun for a,c,q in((0,0,p[2]),(0,0,-1),(.2,.1,3.))),default=0)
        print(s,k,m.maximum,m.maximum_gap,'own better by %.2g'%(m.neg_ll()-b))
