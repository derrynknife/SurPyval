E=None
"""Whole models on the issue's 75 units: the reported log-likelihood against 400 digits at the reported parameters."""
import sys; sys.path.append(sys.argv[1])
import mpmath as mp,numpy as np,surpyval as sp,warnings; warnings.simplefilter("ignore"); mp.mp.dps=400; M=mp.mpf; E=mp.exp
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

from surpyval.univariate.regression import _likelihood as L
calls=[0]; old=getattr(L,"_across",None)
def counted(*a,**k): calls[0]+=1; return old(*a,**k)
if old: L._across=counted
from surpyval import ParametricCompetingRisksRegression as CR
r=np.random.default_rng(2046); n=150; z=r.integers(0,2,n).astype(float)
def draw(a,b):
    u=1+a*r.exponential(size=n)/b; return np.where(u>0,np.log(np.maximum(u,1e-300))/a,np.inf)
ta,tb=draw(-1.5,.9*np.exp(.4*z)),draw(-.8,.3*np.ones(n)); T=np.minimum(ta,tb); ent=np.where(r.random(n)<.3,r.uniform(0,1.5,n),0.)
grid=np.array([0,.2,.5,1,2,5,12,40.]); k=np.isfinite(T)&(T<40)&(T>ent); keep=k|~np.isfinite(T); 
lo=np.where(k,grid[np.searchsorted(grid,np.where(k,T,1))-1],40.); hi=np.where(k,grid[np.minimum(np.searchsorted(grid,np.where(k,T,1)),7)],40.); lo=np.where(k,np.maximum(lo,ent),lo)
ev=np.array(["a" if p<q else "b" for p,q in zip(ta,tb)],dtype=object); ev[~k]=None; cc=np.where(k,2,1); ent=ent[keep]; X=np.c_[lo,hi][keep]; ev=ev[keep]; cc=cc[keep]; z=z[keep]
m=CR.fit(X,z[:,None],ev,c=cc,tl=ent,model=sp.PH(sp.Gompertz)); print("CR",getattr(m,"maximum",None),{q:np.round(v.params,4).tolist() for q,v in m.models.items()},"calls of the shortcut",calls[0])
mp.mp.dps=40; S=M(0); par={q:[M(float(v)) for v in w.params] for q,w in m.models.items()}
for i in range(len(z)):
    g={q:(w[0],w[1]*E(w[2]*z[i])) for q,w in par.items()}; A=lambda t:sum(H(t,*g[q]) for q in g); st=A(M(ent[i]))
    S+= -A(M(X[i,0]))+st if cc[i]==1 else mp.log(mp.quad(lambda t:E(lh(t,*g[ev[i]])-A(t)+st),mp.linspace(M(X[i,0]),M(X[i,1]),9)))
print("  reported",m.neg_ll(),"exact",float(-S)); mp.mp.dps=400
from surpyval.multivariate import CopulaRegression,Clayton
o=np.r_[np.arange(59,-1,-1),np.arange(74,59,-1)]; two=np.c_[x,x[o]]; c2=np.c_[c,c[o]]; t=np.stack([np.c_[tl,tl],np.c_[tr,tr]],axis=2); ZZ=[Z[:,None],Z[o][:,None]]; calls[0]=0
for how in ("IFM","MLE"):
    try:
        m=CopulaRegression.fit(two,Z=ZZ,c=c2,t=t,copula=Clayton,margins=[sp.PH(sp.Gompertz)]*2,how=how); print("copula",how,getattr(m,"maximum",None),"loglik",-m.neg_ll(),"calls",calls[0],[np.round(v.params,5).tolist() for v in m.margins])
        for v in m.margins: q=[M(float(w)) for w in v.params]; print("   the margin's own exact log-likelihood there",ll(lambda z:(q[0],q[1]*E(q[2]*z))))
    except Exception as e: print("copula",how,type(e).__name__,str(e)[:300])
