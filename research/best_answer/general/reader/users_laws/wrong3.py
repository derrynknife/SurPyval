import warnings,sys; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
from laws import mine
np.seterr(all="ignore"); D=mine("Weibull")
F=lambda t,a,s: np.asarray(D.ff(np.asarray(t,float),a,s))
A=np.linspace(1,25,481); B=np.r_[np.exp(np.linspace(-2,7,181))]
def table(ll):
    g=np.array([[ll(a,s) for s in B] for a in A]); g[~np.isfinite(g)]=-np.inf
    top=g.max(0); return [(round(float(B[j]),1),round(float(top[j]),5)) for j in (60,90,110,130,150,170,180)], round(float(g.max()),5), round(float(B[g.max(0).argmax()]),2)
if sys.argv[1]=="mps":
    xs=np.array([2.,5.,5.5,14.]); m=D.fit(xs,how="MPS"); k=m.maximum_check()
    print("MPS",m.maximum_exists,k.status,k.exists_theorem,k.theorem,table(lambda a,s: np.log(np.diff(np.r_[0,F(xs,a,s),1])).sum()))
else:
    lo=np.array([4,4,4,4,10,6,8,12.]); e=np.array(list("aaaaabbb"),dtype=object); X=np.c_[lo,lo+1]
    m=sp.ParametricCompetingRisks.fit(X,e,c=np.full(8,2),dist=D); k=m.maximum_check(); print(m.maximum,m.maximum_exists,k.status,k.why[:200],"|",k.exists_theorem,k.theorem)
    print({c:np.round(v.params,3) for c,v in m.models.items()} if hasattr(m,"models") else "")
    from scipy.integrate import quad
    # other cause held at its fit: chance of an 'a' in each range, integral of f_a S_b
    mb=[v for c,v in m.models.items() if c=="b"][0]; pb=np.asarray(mb.params,float)
    S=lambda t,p: np.asarray(D.sf(np.asarray(t,float),*p)); 
    def lla(a,s):
        out=0.
        for l,ev in zip(lo,e):
            t=np.linspace(l,l+1,401); Sa,Sb=S(t,(a,s)),S(t,pb)
            out+=np.log(max(-np.sum(np.diff(Sa)*.5*(Sb[1:]+Sb[:-1])) if ev=="a" else -np.sum(np.diff(Sb)*.5*(Sa[1:]+Sa[:-1])),1e-300))
        return out
    A=np.linspace(3.9,5.1,49); print(table(lla)); pa=np.asarray([v for c,v in m.models.items() if c=="a"][0].params,float); print("at fit",lla(*pa),pa)
