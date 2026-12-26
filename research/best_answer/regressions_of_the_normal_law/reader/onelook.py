"""The table under Corollary 1 (regressions.rst): each row by the package, by S,
and the units of the last row put in other groups."""
import warnings,numpy as np,surpyval as sp
from scipy.stats import norm
warnings.simplefilter("ignore"); L=np.log
T=[("1 only 2 fails",[(5,-1,1),(3,1,1)],[(9,-1,1),(8,1,1)]),("2 only 1 fails",[(2,-1,1),(5,-1,1),(3,1,1)],[(4,1,1)]),("3 only 3 fails",[(2,-1,1),(3,1,1)],[(2,-1,1),(3,1,1)]),
("4",[(2,-1,1),(4,-1,1),(3,1,10)],[(20,-1,5),(40,-1,5),(30,1,1)]),("5 one best",[(2,-1,1),(5,-1,1),(3,1,1)],[(20,-1,1),(50,-1,1),(30,1,10)]),
("5 regrouped",[(2,-1,1),(5,-1,1),(30,1,10)],[(20,-1,1),(50,-1,1),(3,1,1)]),("5 failed | running",[(2,-1,1),(5,-1,1),(20,-1,1),(50,-1,1)],[(3,1,1),(30,1,10)])]
wt={"Weibull":lambda F,R:R*L((F+R)/R),"LogLogistic":lambda F,R:F*R/(F+R),"LogNormal":lambda F,R:(F+R)*norm.pdf(norm.ppf(F/(F+R)))}
for name,A,B in T:
    U=[(x,c,n,g) for g,Q in enumerate((A,B)) for x,c,n in Q]; x,c,n,g=map(np.array,zip(*U)); mean=lambda q,G=slice(None):np.sum(n*L(x)*(c==q))/np.sum(n*(c==q))
    out={}
    for law in wt:
        S=0
        for G in (0,1):
            i=g==G; F=n[i&(c==-1)].sum(); R=n[i&(c==1)].sum()
            if F and R: S+=wt[law](F,R)*(np.sum((n*L(x))[i&(c==-1)])/F-np.sum((n*L(x))[i&(c==1)])/R)
        for k in ("AFT","PH","PO"):
            if (law,k) not in(("Weibull","AFT"),("Weibull","PH"),("LogNormal","AFT"),("LogLogistic","AFT"),("LogLogistic","PO")): continue
            try: m=getattr(sp,k)(getattr(sp,law)).fit(x=x.astype(float),c=c,n=n,Z=g); r=m.maximum
            except Exception as e: r=type(e).__name__
            out[law+k]=(round(float(S),3),r)
    print(name,"mean log failed %.2f running %.2f"%(mean(-1),mean(1)),out)
