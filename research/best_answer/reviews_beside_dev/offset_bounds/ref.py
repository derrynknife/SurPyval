"""The bound of a model with an offset from the likelihood written here: at each offset of the estimate's own stretch the quantity is held and
one number is left, in which minus the log-likelihood is convex: its least over a fine grid of offsets, refined."""
import numpy as np
from scipy.special import log_ndtr
INF=np.inf
def lf(nm,z):
    if nm=="Weibull": return z-np.exp(np.minimum(z,700))
    if nm=="LogNormal": return -z*z/2-.5*np.log(2*np.pi)
    return z-2*np.logaddexp(0,z)
def lS(nm,z): return -np.exp(np.minimum(z,700)) if nm=="Weibull" else log_ndtr(-z) if nm=="LogNormal" else -np.logaddexp(0,z)
def lF(nm,z):
    if nm=="Weibull": w=np.exp(np.minimum(z,700)); return np.where(w<1e-8,z-w/2,np.log(-np.expm1(-w)))
    return log_ndtr(z) if nm=="LogNormal" else -np.logaddexp(0,-z)
def lP(nm,a,b):
    # F(b)-F(a), b>a
    if nm=="Weibull": w=np.exp(np.minimum(a,700)); return -w+np.log(-np.expm1(-w*np.expm1(np.minimum(b-a,700))))
    if nm=="LogisticX" : return 0
    if nm=="LogLogistic": return lF(nm,b)+lS(nm,a)+np.log(-np.expm1(-(b-a)))
    up=a+b>0; hi=np.where(up,log_ndtr(-a),log_ndtr(b)); lo=np.where(up,log_ndtr(-b),log_ndtr(a)); return hi+np.log(-np.expm1(np.minimum(lo-hi,-1e-300)))
def nll(nm,D,g,a,b):
    """D=(x,x2,c,n); arrays g,a,b of one shape; z=a+b log(x-g)"""
    x,x2,c,n=D; g,a,b=(np.asarray(v,float)[...,None] for v in (g,a,b))
    with np.errstate(all="ignore"):
        L1=np.log(np.where(x>g,x-g,1.)); L2=np.log(np.where(x2>g,x2-g,1.)); z,z2=a+b*L1,a+b*L2; ah=x>g
        v=np.where(c==0,np.where(ah,L1-np.log(b)-lf(nm,z),INF),np.where(c==1,np.where(ah,-lS(nm,z),0.),np.where(c==-1,np.where(ah,-lF(nm,z),INF),np.where(ah,-lP(nm,z,z2),np.where(x2>g,-lF(nm,z2),INF)))))
        s=np.sum(n*v,-1); return np.where(np.isnan(s)|(b[...,0]<=0),INF,s)
def least1(f,lo,hi,it=14,k=9):
    """least of convex f(x) (x: array m by k) on brackets lo,hi of length m"""
    lo,hi=lo.copy(),hi.copy(); r=np.arange(len(lo))
    for _ in range(it):
        X=lo[:,None]+(hi-lo)[:,None]*np.linspace(0,1,k); v=f(X); m=np.argmin(v,1); lo,hi=X[r,np.maximum(m-1,0)],X[r,np.minimum(m+1,k-1)]
    return v[r,m],X[r,m]
def profile(nm,D,gs,kind,val,t=None,zp=None,scale=1.):
    """least over the free number at offsets gs; kind z (standard value at t), q (time val for standard value zp), loc, shape"""
    G=gs[:,None]
    if kind in("z","q"):
        T=t if kind=="z" else val; z0=val if kind=="z" else zp; ok=gs<T
        with np.errstate(all="ignore"): lt=np.log(np.where(ok,T-gs,1.))[:,None]
        f=lambda X:np.where(ok[:,None],nll(nm,D,np.broadcast_to(G,X.shape),z0-np.exp(X)*lt,np.exp(X)),INF); lo,hi=-7.,14.
    elif kind=="loc": f=lambda X:nll(nm,D,np.broadcast_to(G,X.shape),-np.exp(X)*val,np.exp(X)); lo,hi=-7.,14.
    else: f=lambda X:nll(nm,D,np.broadcast_to(G,X.shape),-val*X,np.full(X.shape,val)); x=D[0]; lo,hi=None,None
    if lo is None:
        w=np.log(np.maximum(np.max(D[1][np.isfinite(D[1])])-gs,1e-300)); return least1(f,w-60./min(val,1)-3,w+20/val+3,16)
    return least1(f,np.full(len(gs),lo),np.full(len(gs),hi),16)
