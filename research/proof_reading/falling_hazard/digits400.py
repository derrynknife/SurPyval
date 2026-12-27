"""The log chance of a window by a regression, its value and slopes, against 60 digits: laws, links, windows of every width."""
import sys; sys.path.append(sys.argv[1])
import json,mpmath as mp,numpy as np,surpyval as sp,warnings; warnings.simplefilter("ignore"); mp.mp.dps=400
from autograd import grad; from surpyval.univariate.regression import _likelihood as L
E=mp.exp
def nH(z): return -mp.log(mp.erfc(z/mp.sqrt(2))/2)
H0={"Gompertz":lambda x,a,b:b/a*mp.expm1(a*x),"Weibull":lambda x,a,b:(x/a)**b,"LogLogistic":lambda x,a,b:mp.log1p((x/a)**b),"LogNormal":lambda x,m,s:nH((mp.log(x)-m)/s),"Normal":lambda x,m,s:nH((x-m)/s),
 "Logistic":lambda x,m,s:mp.log1p(E((x-m)/s)),"Gumbel":lambda x,m,s:E((x-m)/s),"Exponential":lambda x,l:l*x}
def link(kind,h,x,g,p):
    if kind=="PH": return h(x,*p)*E(g)
    if kind=="AFT": return h(x*E(g),*p)
    if kind=="PO": return mp.log1p(E(-g)*mp.expm1(h(x,*p)))
    if kind=="AH": return h(x,*p)+g*x
r=np.random.default_rng(int(sys.argv[2])); res=[]; n=0
while n<int(sys.argv[3]):
    kind=["PH","AFT","PO","AH"][int(r.integers(4))]; nm=list(H0)[int(r.integers(8))] if r.random()<.65 else "Gompertz"
    p={"Gompertz":[float(r.choice([-1,-1,1])*10**r.uniform(-2,.8)),float(10**r.uniform(-13,0))],"Weibull":[float(10**r.uniform(-1,2)),float(10**r.uniform(-2,.9))],"LogLogistic":[float(10**r.uniform(-1,2)),float(10**r.uniform(-2,.9))],"LogNormal":[float(r.normal(1,2)),float(10**r.uniform(-.5,2.5))],"Normal":[float(r.normal(10,5)),float(10**r.uniform(-.3,1.5))],"Logistic":[float(r.normal(10,5)),float(10**r.uniform(-.3,1.5))],"Gumbel":[float(r.normal(10,5)),float(10**r.uniform(-.3,1.5))],"Exponential":[float(10**r.uniform(-9,0))]}[nm]
    lo=float(10**r.uniform(-1,2)); hi=lo*(1+10**float(r.uniform(-9,1.5))); z=float(r.normal()); be=float(r.normal(0,.6)) if kind!="AH" else abs(float(r.normal(0,.05)))*np.sign(z); g=be*z; q=[mp.mpf(v) for v in p]
    try: h1,h2=(link(kind,H0[nm],mp.mpf(v),mp.mpf(be)*mp.mpf(z),q) for v in (lo,hi)); ex=-h1+mp.log(-mp.expm1(h1-h2))
    except Exception: continue
    if not (mp.isfinite(ex) and ex>-650 and h2>h1): continue
    try: F=getattr(sp,kind)(getattr(sp,nm)); f=lambda v:L.model_log_window(F,np.array([lo]),np.array([hi]),np.array([[z]]),*[v[i] for i in range(len(v))])[0]; v=np.array([*p,be]); got=float(f(v)); s=np.asarray(grad(f)(v))
    except Exception as err: res.append([nm,kind,"raised",type(err).__name__+str(err)[:80],[lo,hi,p,be,z]]); n+=1; continue
    def exact(*u): a,b=(link(kind,H0[nm],mp.mpf(w),u[-1]*mp.mpf(z),u[:-1]) for w in (lo,hi)); return -a+mp.log(-mp.expm1(a-b))
    U=[mp.mpf(w) for w in v]; se=[float(mp.diff(lambda t,j=j:exact(*[t if k==j else U[k] for k in range(len(U))]),U[j],h=abs(U[j])*mp.mpf(10)**-120)) for j in range(len(U))]
    share=float(E(ex)); res.append([nm,kind,"ok",abs(got-float(ex)),float(max(abs(s-se)/(np.abs(se)+1e-6*(1+abs(float(ex)))))),float(ex),got,[lo,hi,p,be,z],s.tolist(),se]); n+=1
json.dump(res,open(sys.argv[4],"w"))
