"""Whole models on the issue's 75 units: the reported log-likelihood against 400 digits at the reported parameters."""
import sys; sys.path.append(sys.argv[1])
import mpmath as mp,numpy as np,surpyval as sp,warnings; warnings.simplefilter("ignore"); mp.mp.dps=400; M=mp.mpf
rng=np.random.default_rng([289,0]); Z=rng.integers(0,2,75).astype(float)
left=1+.3*np.log(rng.random(60))/(.2*np.exp(.4*Z[:60])); life=np.where(left>0,np.log(np.maximum(left,1e-300))/-.3,np.inf); end=rng.uniform(5,15,60)
late=60+np.log(1-rng.random(15)*(1-np.exp(-1.5)))/-.3; x=np.round(np.r_[np.minimum(life,end),late],3); c=np.r_[life>end,np.zeros(15)].astype(int)
tl,tr=np.repeat([0.,60.],[60,15]),np.repeat([np.inf,65.],[60,15])
H=lambda t,a,b:b/a*mp.expm1(a*t); lh=lambda t,a,b:mp.log(b)+a*t
def lw(l,u,a,b): return -H(l,a,b)+mp.log(-mp.expm1(H(l,a,b)-H(u,a,b)))
def ll(par):
    s=M(0)
    for i in range(75):
        a,b=par(Z[i]); s+=-H(M(x[i]),a,b)+(lh(M(x[i]),a,b) if c[i]==0 else 0)
        if tl[i]>0: s-=lw(M(60),M(65),a,b)
    return float(s)
def say(n,m,par): print(n,getattr(m,"maximum",None),np.round(m.params,5).tolist(),"log-likelihood %.6f exact %.6f"%(-m.neg_ll(),ll(par)))

E=mp.exp
kw=dict(Z=Z[:,None],c=c,tl=tl,tr=tr)
m=sp.PH(sp.Gompertz).fit(x,**kw); p=[M(float(v)) for v in m.params]; say("PH",m,lambda z:(p[0],p[1]*E(p[2]*z)))
m=sp.AFT(sp.Gompertz).fit(x,**kw); q=[M(float(v)) for v in m.params]; say("AFT",m,lambda z:(q[0]*E(q[2]*z),q[1]*E(q[2]*z)))
try:
    m=sp.Distributional(sp.Gompertz).fit(x,**kw); say("Distributional",m,lambda z:tuple(M(float(v)) for v in [np.ravel(w)[0] for w in m.model._dist_params_at(np.array([[z]]),m.params)]))
except Exception as e: print("Distributional",type(e).__name__,str(e)[:200])
# competing risks: the late units known to a window, one cause
from surpyval.multivariate import CopulaRegression,Clayton
from surpyval import ParametricCompetingRisksRegression as CR
X=np.c_[x,x]; X[60:]=[60.5,64.5]; cc=c.copy(); cc[60:]=2; X[60:,0]+=np.linspace(0,1,15); ev=np.array([None if k==1 else ("a" if j%3 else "b") for j,k in enumerate(cc)],dtype=object)
for d in ("Gompertz","Weibull"):
    try:
        m=CR.fit(X,Z[:,None],ev,c=cc,tl=tl,model=sp.PH(getattr(sp,d))) if True else 0
        print("CR",d,m.neg_ll(),{k:np.round(v.params,5).tolist() for k,v in getattr(m,"models",{}).items()})
        if d=="Gompertz":
            S=M(0); par={k:[M(float(v)) for v in w.params] for k,w in m.models.items()}
            for i in range(75):
                g={k:(w[0],w[1]*E(w[2]*Z[i])) for k,w in par.items()}; A=lambda t:sum(H(t,*g[k]) for k in g); st=A(M(tl[i]))
                if cc[i]==1: S-=A(M(X[i,0]))-st
                elif cc[i]==0: S+=lh(M(X[i,0]),*g[ev[i]])-A(M(X[i,0]))+st
                else:
                    mp.mp.dps=50; S+=mp.log(mp.quad(lambda t:E(lh(t,*g[ev[i]])-A(t)+st),mp.linspace(M(X[i,0]),M(X[i,1]),6))); mp.mp.dps=400
            print("   exact",float(-S))
    except Exception as e: print("CR",d,type(e).__name__,str(e)[:250])
# copula regression: both lives as above, the second the first's own order turned
two=np.c_[x,x[np.r_[np.arange(59,-1,-1),np.arange(74,59,-1)]]]; c2=np.c_[c,c[np.r_[np.arange(59,-1,-1),np.arange(74,59,-1)]]]
for how in ("MLE","IFM"):
    try:
        m=CopulaRegression.fit(two,Z=[Z[:,None],Z[:,None]],c=c2,copula=Clayton,margins=sp.PH(sp.Gompertz),tl=np.c_[tl,tl],tr=np.c_[tr,tr],how=how)
        
        print("copula",how,getattr(m,"maximum",None),-m.neg_ll() if hasattr(m,"neg_ll") else m,[np.round(v.params,5).tolist() for v in m.margins],m.params if hasattr(m,"params") else "")
        for v in m.margins: q=[M(float(w)) for w in v.params]; print("   a margin alone at its parameters, exact",ll(lambda z:(q[0],q[1]*E(q[2]*z))), "reported",-v.neg_ll() if hasattr(v,"neg_ll") else "")
    except Exception as e: print("copula",how,type(e).__name__,str(e)[:300])
