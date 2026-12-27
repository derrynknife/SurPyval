"""The likelihood of running+found rows written out with mpmath: at each head's parameters, and searched from many places."""
import re,sys,json,numpy as np,mpmath as mp
from scipy.optimize import minimize
from scipy import stats,special
src=open("wide.py").read(); src=src.split("for s in range(2):")[1].split("                c=np.asarray(c).astype(int)")[0]
import numpy as _n
INF=np.inf; pre=open("wide.py").read(); fam_src=pre[pre.index("FAM={"):pre.index("for s in range(2):")]; exec(fam_src)
def data(fam,s,rn,wn):
    kind,draw,held=FAM[fam]; ns=dict(np=np,INF=INF,FAM=FAM,fam=fam,s=s,kind=kind,draw=draw,held=held,n=24)
    b=src.split("\n"); body="\n".join(l[4:] for l in b if l.startswith("    ")); body=body[:body.index("for rn,(xl")].replace("D=getattr(sp,fam); ","")
    exec(body,ns); xl,xr,c=ns["ROWS"][rn]; tl,tr=ns["WIN"][wn]; f=lambda v,d:np.full(24,d) if v is None else np.broadcast_to(np.asarray(v,float),24).copy()
    return xl,np.asarray(c),f(tl,-INF),f(tr,INF),ns["Z"][:,0]
def S_(fam,x,a,b):
    x=np.maximum(x,0)
    with np.errstate(all="ignore"):
        return {"Weibull":lambda:np.exp(-(x/a)**b),"LogLogistic":lambda:1/(1+(x/a)**b),"LogNormal":lambda:stats.norm.sf((np.log(x)-a)/b),"Gamma":lambda:stats.gamma.sf(x,a,scale=1/b),"Gompertz":lambda:np.exp(-b/a*np.expm1(a*x))}[fam]()
def nll(F,x,c,tl,tr):
    """F(x) the share failed by x, for every row"""
    Fx,Fl,Fr=F(x),F(np.maximum(tl,0))*(tl>-INF),np.where(tr<INF,F(np.where(tr<INF,tr,1.)),1.)
    with np.errstate(all="ignore"): v=np.where(c==1,Fr-Fx,Fx-Fl)/(Fr-Fl); return -np.sum(np.log(v)) if np.all(v>0) else 1e9
def cure(fam,q,Z):  # q: a (log unless LogNormal), log b, logit p, slope of the logit, slope on a
    a=q[0] if fam=="LogNormal" else np.exp(q[0]); p=special.expit(q[2]+q[3]*Z); return a,np.exp(q[1]),p
if __name__=="__main__":
    print("limited share, Gompertz: any shape")
    for s,wn in ((0,"none"),(1,"none"),(1,"left some")):
        x,c,tl,tr,Z=data("Gompertz",s,"running+found",wn); r=np.random.default_rng(5); best=[]
        f=lambda q:nll(lambda t:special.expit(q[2])*(1-S_("Gompertz",t,q[0] or 1e-12,np.exp(q[1]))),x,c,tl,tr)
        for _ in range(60):
            m=minimize(f,[r.normal()*r.choice([.1,1,5]),r.normal(-4,4),r.normal()*2],method="Nelder-Mead",options=dict(maxiter=4000,maxfev=4000,xatol=1e-7,fatol=1e-9)); best.append((round(-m.fun,5),*np.round([m.x[0],np.exp(m.x[1]),special.expit(m.x[2])],4)))
        best.sort(reverse=True); print(s,wn,"best",best[:2],"others",sorted({b[0] for b in best})[-6:]); print("   share constant from the first age on:",[round(-nll(lambda t:np.where(t>=x.min(),p,0.) ,x,c,tl,tr),4) for p in (.7,.75,.8,.9)])
