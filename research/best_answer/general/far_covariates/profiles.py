import sys; sys.path.insert(0,"/tmp/claude-0/s/744131240918/scratchpad/w/sw")
import sweep as S, numpy as np, warnings
from scipy.optimize import minimize
from scipy.special import log_ndtr
warnings.simplefilter("ignore")
def nm(f,starts):
    best=(9e9,None)
    for s in starts:
        r=minimize(f,s,method="Nelder-Mead",options=dict(maxiter=6000,maxfev=6000,xatol=1e-9,fatol=1e-11)); r=minimize(f,r.x,method="Nelder-Mead",options=dict(maxiter=6000,maxfev=6000,xatol=1e-10,fatol=1e-12))
        if r.fun<best[0]: best=(r.fun,r.x)
    return best
# LogNormalPH 11: h = h0(t) exp(co (Z-300)), as given Z near -300; H0=-log Phi(-(log t-mu)/s)
x,Z,c,kw,w=S.data("LogNormalPH",11); z=Z[:,0]-300.; lx=np.log(x); print("LogNormalPH 11 codes",c.tolist(),"p",Z.shape[1])
def lh(p,co):
    s=np.exp(p[1]); q=(lx-p[0])/s; far=q<-6; lH0=np.where(far,log_ndtr(q),np.log(-log_ndtr(-np.maximum(q,-6)))); lh0=-q*q/2-.5*np.log(2*np.pi)-np.log(s)-lx-log_ndtr(-q)
    le=co*z+(Z[:,1]-300.)*p[2]; H=np.exp(lH0+le)
    ll=np.where(c==0,lh0+le-H,np.where(c==1,-H,np.log(-np.expm1(-H)))); v=-ll.sum(); return v if np.isfinite(v) else 1e12
def start(co):
    # where H0*exp(300*|co|) is of order 1: log t far below mu
    out=[]
    L=-300*co  # need log H0 ~ -L... H0 = exp(300 co)
    for ls in (-1.5,-.5,.5,1.5,2.5):
        s=np.exp(ls); target=300*co # log H0 at the middle
        q=-np.sqrt(max(-2*target,0)) if target<0 else np.sqrt(2*np.exp(min(target,600)))
        out.append([np.median(lx)-q*s,ls])
    return out
cs=[-12,-10.0721,-6,-4,-3,-2,-1.5917,-1.2,-1,-.5,0,.5,2.]
def start2(co):
    out=[]
    for c1 in (-3.,-1.,0.,1.,3.):
        L=-(co+c1)*-300.; L=300*(co+c1)   # the middle's log H0 has to be this
        for ls in (-2,-1.,0.,1.,2.,3.):
            s=np.exp(ls); q=-np.sqrt(-2*L) if L<-2 else np.sqrt(2*np.exp(L)) if L<12 else 0
            out.append([np.median(lx)-q*s,ls,c1])
    return out
for k in cs:
    v=nm(lambda p:lh(p,k),start2(k)); print("   coef",k,"deviance from the fit",round(2*(v[0]-47.96329235),4),v[1])
# WeibullPO 6: odds of survival? S/(1-S) scaled
x,Z,c,kw,w=S.data("WeibullPO",6); z=Z[:,0]+30.; t=np.median(x); lx=np.log(x); print("WeibullPO 6 codes",c.tolist())
def po(p,co,s0,sgn):
    # log odds of failure at t with z=30 held: base log odds l0(t) = log(expm1(H)); l = l0 + sgn*co*z
    be=np.exp(p[0]); la=p[1]; H=np.exp(be*(lx-la)); 
    l0=np.where(H<30,np.log(np.expm1(np.minimum(H,30))),H); Ht=np.exp(be*(np.log(t)-la)); lt=np.log(np.expm1(Ht)) if Ht<30 else Ht
    if s0 is not None: co=(np.log((1-s0)/s0)-lt)/30.
    else: co=p[2]
    l=l0+co*z; dl=np.log(be)+be*(lx-la)-lx-np.log(-np.expm1(-H)); 
    ll=np.where(c==0,dl+l-2*np.logaddexp(0,l),np.where(c==1,-np.logaddexp(0,l),l-np.logaddexp(0,l))); v=-ll.sum(); return v if np.isfinite(v) else 1e12
S0=[[a,b] for a in(-1.,0,1.,2.) for b in(-5.,0.,2.,3.,5.,8.,14.,30.,80.)]
top=nm(lambda p:po(p,None,None,1),[s+[u] for s in S0 for u in(-15.,-5.,0,5.,15.)][::3]); print("  best",top)
S0=S0+[[a,b] for a in(-.5,.5,1.5) for b in(3.5,10.,20.,50.,120.,200.,300.)]
for s0 in (.17,.18,.19,.2048,.7474,.755,.758,.765,.7859): print("   S",s0,"deviance",round(2*(nm(lambda p:po(p,None,s0,1),S0)[0]-min(top[0],21.11577971)),4))
