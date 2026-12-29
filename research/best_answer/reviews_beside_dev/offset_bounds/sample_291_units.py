import sys,warnings; warnings.simplefilter('ignore'); sys.path.insert(0,'ob'); import numpy as np, surpyval as sp; from run import case
from scipy.optimize import minimize,brentq
nm,D,kw,r,u=case(291); X,Y=kw['xl']/u,kw['xr']/u
def right(M,xl,xr):
    ex=xl==xr; f1=xl[ex].min(); inf=np.isinf(xr)
    def nl(g,a,b):
        S=lambda x:np.exp(-(np.maximum(x-g,0)/a)**b); t=(xl[ex]-g)/a; o=~ex; return -(np.sum(np.log(b/a)+(b-1)*np.log(t)-t**b)+np.sum(np.log(S(xl[o])-np.where(inf[o],0,S(np.where(inf[o],0,xr[o]))))))
    base=nl(M.gamma,*M.params); s=max(abs(M.params[0]),0)/5.62
    def dev(Q):
        def f(w): g=f1-s*np.exp(w[0]); b=np.exp(w[1]); v=nl(g,(Q-g)/np.log(2)**(1/b),b) if Q>g else 1e9; return v if np.isfinite(v) else 1e9
        with np.errstate(all='ignore'): return 2*(min(minimize(f,z,method='Nelder-Mead',options=dict(xatol=1e-10,fatol=1e-13,maxiter=4000)).fun for z in([.8,1.2],[1.5,1.5],[.3,1]))-base)
    return brentq(lambda q:dev(q*s)-3.841458820694124,-11.25/1,-11.1)*s,dev
for name,a,b in(('times 1e5',X,Y),('4 digits',np.round(X,4),np.round(Y,4)),('3 digits',np.round(X,3),np.round(Y,3)),('as is',kw['xl'],kw['xr']),('2 digits x 1e-5',np.round(X,2)*1e-5,np.round(Y,2)*1e-5)):
    M=sp.Weibull.fit(xl=a,xr=b,offset=True); q=np.ravel(M.quantile_cb(.5,alpha_ci=.05,method='lr'))[1]
    try: e,dev=right(M,a,b); print(name,'gives',q,'right',e,'deviance at given %.5f'%dev(q),flush=True)
    except Exception as x: print(name,q,repr(x))
