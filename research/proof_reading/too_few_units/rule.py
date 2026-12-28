"""Which parameters the scores do not tell of: those in a direction in which
no unit has a score."""
import numpy as np,surpyval as sp,warnings; warnings.simplefilter("ignore")
from surpyval.utils import weights as W
keep=W.units_too_few; got=[]
def spy(bread,s,n,w,rows):
    free=np.any(bread!=0,axis=0); sd=np.sqrt(np.diag(bread)[free]); A=(s[:,free]*sd)*(np.sqrt(np.asarray(n,float))*w)[:,None]
    U,e,Vt=np.linalg.svd(A,full_matrices=False); null=Vt[e<1e-5]; got[:]=[np.any(np.abs(null)>1e-4,axis=0) if len(null) else None, keep(bread,s,n,w,rows)]; return None
W.units_too_few=spy
r=np.random.default_rng(4); N=400; site=r.integers(0,4,N); x=r.weibull(2,N)*10; c=(r.random(N)<.3)*1; c[0]=0; w=r.gamma(3,1,N); g=r.normal(size=N); one=np.zeros(N); one[0]=1
Z=np.column_stack([g,np.eye(4)[site][:,1:],one]); s2=r.integers(1,4,N); s2[0]=0; Z2=np.column_stack([g,np.eye(4)[s2][:,1:]]); two=one.copy(); two[1]=1
for F in("WeibullPH","WeibullAFT","LogNormalAFT","WeibullPO","ExponentialPH"):
    for l,z in(("own group",Z),("reference group",Z2),("a group of two",np.column_stack([g,two])),("plain",Z[:,:-1])):
        m=getattr(sp,F).fit(x,z,c=c,w=w); se=m.standard_errors(); print(F,l,"untold:",None if got[0] is None else [p for p,q in zip(m.summary().index if hasattr(m.summary().index,"tolist") else range(9),got[0]) if q],got[1], se.round(3))
