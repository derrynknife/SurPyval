"""Local maxima from failures tied at the end of their groups (no late entry): the words 'as the hazards grow' must not come; restored too, large too, competing causes."""
import numpy as np,warnings,surpyval as sp,collections,json; warnings.simplefilter("ignore")
from surpyval.univariate.regression.frailty.frailty_fitter import FrailtyFitter
C=collections.Counter()
def look(k,m):
    if m.maximum!="local maximum": C[k,m.maximum]+=1; return
    for w,q in (("fit",m),("restored",type(m).from_dict(json.loads(json.dumps(m.to_dict()))))):
        s=" ".join(repr(q).split()); C[k,w,q.maximum_exists,"grow" if "as the hazards grow" in s else "no highest" if "no highest point" in s else "NONE"]+=1
    try: m.param_cb("theta",method="lr"); C[k,"lr given"]+=1
    except Exception as e: C[k,"lr:"+("grow" if "hazards grow" in str(e) else "no highest")]+=1
for s in range(30):
    r=np.random.default_rng([9080,s]); G=[5,12,90][s%3]; k=r.integers(1,4,G); k[0]=2; g=np.repeat(np.arange(G),k); T=np.round(20*r.weibull(3,G),1)+1; x=T[g]; c=np.zeros(g.size,int); Z=r.normal(size=(g.size,1)) if s%2 else None
    for l in ("gamma","lognormal","positive_stable"):
        try: look(("tied",l,"Z" if Z is not None else ""),FrailtyFitter.create(sp.Weibull,l).fit(x,Z=Z,c=c,groups=g))
        except Exception as e: C["tied",l,"REF"]+=1
    try: look(("tied CR",),sp.CompetingRisksFrailty.fit(x,None,np.where(np.arange(x.size)%2,"a","b"),groups=g))
    except Exception as e: C["CR REF"]+=1
r=np.random.default_rng([9050,73]); G=int(r.integers(4,15)); k=int(r.integers(1,4)); g=np.repeat(np.arange(G),k); th=r.choice([.5,1,2]); u=r.gamma(1/th,th,400*G); u=u[r.random(u.size)<np.exp(-k*u)][:G]; x=1+r.exponential(1,G*k)/u[g]
look(("late",),FrailtyFitter.create(sp.Weibull,"inverse_gaussian").fit(x,groups=g,tl=1.))
for c in sorted(C.items(),key=str): print(*c)
