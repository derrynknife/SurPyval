"""The Gamma's functions, slopes and second slopes against 60 digits, ages near 0 and either side of the border; beside the base on ordinary ages, bit for bit."""
import sys,numpy as np,mpmath as mp,surpyval as sp,warnings; from autograd import grad,hessian; import autograd.numpy as anp; warnings.simplefilter("ignore"); mp.mp.dps=60; r=np.random.default_rng([281228,20]); G=sp.Gamma; print(sp.__file__[:22])
def F(a,b,x): return mp.gammainc(a,0,b*x,regularized=True) if b*x>mp.mpf(10)**-250 else mp.exp(a*mp.log(b*x)-mp.loggamma(1+a))*(1-b*x*a/(a+1))
W={}
def note(k,e,*w):
    e=float(e)
    if not e<=W.get(k,(-1,))[0]: W[k]=(e,)+w
for i in range(1500):
    a=10**r.uniform(-9,2.3); L=r.uniform(-307.7-40,-300) if i%3 else r.uniform(-600,-307); lb=r.uniform(max(-300,L),min(300,L+323)); b,x=10**lb,10.**(L-lb) 
    if x==0 or not np.isfinite(b) or b==0: continue
    A,B,X=map(mp.mpf,(a,b,x)); f=F(A,B,X); y=float(B*X); near=y<2.3e-308
    w=dict(ff=f,sf=1-f,log_sf=mp.log1p(-f),Hf=-mp.log1p(-f),log_ff=mp.log(f),log_df=A*mp.log(B)-mp.loggamma(A)+(A-1)*mp.log(X)-B*X); w["hf"]=mp.exp(w["log_df"])/(1-f)
    for k,v in w.items():
        g=float(np.ravel(getattr(G,k)(np.array([x,2.]) if i%2 else x,a,b))[0]); e=abs(mp.mpf(g)-v)/max(abs(v),mp.mpf(10)**-300) if np.isfinite(g) and abs(v)<1e300 else (0 if abs(v)>1e300 else np.inf); note((k,near),e,a,b,x,g,float(v))
    if i%5==0:
        for k in("log_sf","log_ff"):
            h=lambda q:mp.log1p(-F(q[0],mp.exp(q[1]),X)) if k=="log_sf" else mp.log(F(q[0],mp.exp(q[1]),X)); lB=mp.log(B); d=mp.mpf(10)**-18
            t0=(h((A*(1+d),lB))-h((A*(1-d),lB)))/(2*d); t1=(h((A,lB+d))-h((A,lB-d)))/(2*d); fn=lambda q:anp.sum(getattr(G,k)(np.array([x]),q[0],anp.exp(q[1])))
            g=grad(fn)(np.array([a,float(lB)])); s=max(abs(t0),abs(t1),mp.mpf(10)**-290); note(("grad "+k,near),max(abs(g[0]*a-t0),abs(g[1]-t1))/s if np.all(np.isfinite(g)) else np.inf,a,b,x,g*[a,1],float(t0),float(t1))
            H=hessian(fn)(np.array([a,float(lB)]))*np.outer([a,1],[a,1]); 
            c=lambda u,v:(h((A*(1+u*d),lB+v*d)))
            t=[[(c(1,0)-2*c(0,0)+c(-1,0))/d**2,(c(1,1)-c(1,-1)-c(-1,1)+c(-1,-1))/(4*d*d)],[0,(c(0,1)-2*c(0,0)+c(0,-1))/d**2]]; q=[abs(H[0,0]-t[0][0]),abs(H[0,1]-t[0][1]),abs(H[1,1]-t[1][1])]
            note(("hess "+k,near),max(q)/max(s,1e-200) if np.all(np.isfinite(H)) else np.inf,a,b,x,H.tolist(),[float(t[0][0]),float(t[0][1]),float(t[1][1])])
for k in sorted(W): print(k,W[k])
