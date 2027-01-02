import sys, time, warnings, numpy as np, surpyval as sp
from scipy.special import log_ndtr
warnings.simplefilter("ignore"); np.seterr(all="ignore")
LS=.5*np.log(2*np.pi)
def lmass(a,b):
    f=a>0; a,b=np.where(f,-b,a),np.where(f,-a,b)
    la,lb=log_ndtr(a),log_ndtr(b); return lb+np.log1p(-np.exp(la-lb))
def pw(z,p,k): return np.where(np.isfinite(z),z,0.)**k*p
def stretch(l,r,mu,s):
    """log mass, and mean and covariance of (y,-y^2/2) for y cut to [l,r]"""
    a,b=(l-mu)/s,(r-mu)/s; L=lmass(a,b)
    pa,pb=np.exp(-.5*a*a-LS-L),np.exp(-.5*b*b-LS-L)
    M=[np.ones_like(a)]; M.append(pa-pb)
    for k in (2,3,4): M.append((k-1)*M[k-2]+pw(a,pa,k-1)-pw(b,pb,k-1))
    # u=y-mu: (y,-y^2/2) = (mu+s z, -(mu+s z)^2/2)
    m1=M[1]; v11=M[2]-m1**2; v12=M[3]-m1*M[2]; v22=M[4]-M[2]**2
    Ey=mu+s*m1; Et=-.5*(mu*mu+2*mu*s*m1+s*s*M[2])
    Vy=s*s*v11; Cyt=-(mu*s*s*v11+.5*s**3*v12); Vt=mu*mu*s*s*v11+mu*s**3*v12+.25*s**4*v22
    return L,Ey,Et,Vy,Cyt,Vt
class D:
    def __init__(d,l,r,tl,tr,n):
        d.ex=l==r; d.l,d.r,d.tl,d.tr,d.n=l,r,tl,tr,n; d.w=np.isfinite(tl)|np.isfinite(tr); d.looks=0
    def at(d,mu,s):
        d.looks+=1; e=d.ex; n=d.n; y=d.l[e]
        ll=np.sum(n[e]*(-.5*((y-mu)/s)**2-np.log(s)-LS)); g=np.array([np.sum(n[e]*y),np.sum(n[e]*-.5*y*y)]); H=np.zeros((2,2))
        for (l,r,m,q) in ((d.l[~e],d.r[~e],n[~e],1),(d.tl[d.w],d.tr[d.w],n[d.w],-1)):
            if len(l):
                L,Ey,Et,V,C,T=stretch(l,r,mu,s); ll+=q*np.sum(m*L); g+=q*np.array([m@Ey,m@Et]); H+=q*np.array([[m@V,m@C],[m@C,m@T]])
        k=~d.w; N=np.sum(n[k]); N0=np.sum(n[~e&k])  # open windows: the whole line; ranges carry their own mass
        N=np.sum(n[k&e]); 
        # exact rows in an open window: -A_F of the whole line
        g-=N*np.array([mu,-.5*(mu*mu+s*s)]); H-=N*np.array([[s*s,-mu*s*s],[-mu*s*s,mu*mu*s*s+.5*s**4]])
        # rows that are not exact in an open window: range less the whole line
        g-=N0*np.array([mu,-.5*(mu*mu+s*s)]); H-=N0*np.array([[s*s,-mu*s*s],[-mu*s*s,mu*mu*s*s+.5*s**4]])
        return ll,g,H
def solve(d,mu,s,tol=1e-10,most=200):
    """climb in (eta,k)=(mu/s^2,1/s^2): Newton where the matrix is negative definite, else the best mean at a held spread first, then along the curve"""
    k=1/s**2; e=mu*k; ll,g,H=d.at(mu,s)
    for _ in range(most):
        nd=H[0,0]<0 and np.linalg.det(H)>0
        if nd: st=-np.linalg.solve(H,g)
        else:
            de=-g[0]/H[0,0] if H[0,0]<0 else np.sign(g[0])*.1*np.sqrt(k); slope=g[1]-H[0,1]/H[0,0]*g[0] if H[0,0]<0 else g[1]
            dk=np.sign(slope)*.5*k; st=np.array([de-(H[0,1]/H[0,0]*dk if H[0,0]<0 else 0),dk])
        dec=g@st
        if nd and dec<tol: return e/k,k**-.5,ll,True
        t=1.
        if k+st[1]<=0: t=.9*k/-st[1]
        for _ in range(40):
            k2,e2=k+t*st[1],e+t*st[0]; new=d.at(e2/k2,k2**-.5)
            if np.isfinite(new[0]) and new[0]>=ll+1e-4*t*dec-1e-12*abs(ll): break
            t/=2
        else: return e/k,k**-.5,ll,False
        k,e=k2,e2; ll,g,H=new
        if not(1e-8<k<1e8): return e/k,k**-.5,ll,False
    return e/k,k**-.5,ll,False
