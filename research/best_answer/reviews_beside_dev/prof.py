"""Refused samples: the profile in theta (gamma, own likelihood): does it fall anywhere (an ordinary peak missed)?"""
import numpy as np,warnings; warnings.simplefilter("ignore")
from scipy.optimize import minimize_scalar,minimize
src=open("endn.py").read(); src=src.split("    kw=dict(tl=tl)")[0].replace("int(sys.argv[1])","48").replace("from common import run; ","")
src+='''
    if s not in (3,9,15,39,45,37,43): continue
    X,I,C=np.array(x),np.array(i),np.array(c); late=s%4==0
    n=np.array([(C[I==g]==0).sum() for g in range(G)]); T=np.array([X[I==g].max() for g in range(G)]); ev=np.log(X[C==0]).sum()
    def pl(th):
        def f(q):
            b=np.exp(q[1]); A=np.exp(q[0]+b*np.log(T/T.max()))
            return -(n.sum()*(q[0]+q[1]-b*np.log(T.max()))+(b-1)*ev-((n+1/th)*np.log1p(th*A)).sum()+sum(np.log1p(th*np.arange(k)).sum() for k in n))
        return max(-minimize(f,q0,method="Nelder-Mead",options=dict(maxiter=4000,maxfev=4000,xatol=1e-9,fatol=1e-12)).fun for q0 in ([0,0.],[0,2.],[3,5.]))
    from scipy.optimize import brentq
    def pb(th):
        L=np.log(T/T.max()); best=(-np.inf,0)
        def g(b):
            h=lambda q:-(n.sum()*q-((n+1/th)*np.logaddexp(0,np.log(th)+q+b*L)).sum())
            r=minimize_scalar(h,bracket=(0,1),tol=1e-13); return -r.fun+n.sum()*(np.log(b)-b*np.log(T.max()))+(b-1)*ev+sum(np.log1p(th*np.arange(k)).sum() for k in n)
        r=minimize_scalar(lambda u:-g(np.exp(u)),bounds=(-3,16),method="bounded",options=dict(xatol=1e-11)); return -r.fun,np.exp(r.x)
    ts=np.geomspace(1e-3,1e4,45); q=[pb(t) for t in ts]; p=np.array([a for a,_ in q]); d=np.diff(p); k=int(d.argmin()); print(s,kind,n.tolist(),"smallest step %.3g"%d.min(),"at theta %.3g beta %.4g"%(ts[k],q[k][1]),"end %.4f beta %.3g"%q[-1],"max %.4f at %.3g"%(p.max(),ts[p.argmax()]))
'''
exec(src)
