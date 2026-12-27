import warnings,json; warnings.simplefilter("ignore")
import surpyval as sp, numpy as np
from surpyval.tests.univariate.parametric.test_every_peak import THREE
X=[4,7,9,12,15]; inf=np.inf
def show(tag,f):
    print("#####",tag)
    try: m=f()
    except Exception as e: print("  fit:",type(e).__name__,str(e)[:200]); return
    s=m.solution
    for k in ("status","gap","exists","measure","n_optima"):
        try: print("  ",k,getattr(s,k),end=";")
        except Exception as e: print("  !!",k,type(e).__name__,str(e)[:150])
    print()
    try: print("   optima",[ (o.params,round(o.below_best,3)) for o in (s.optima or [])] if s.optima is not None else None)
    except Exception as e: print("  !! optima",type(e).__name__,e)
    for k in ("count_optima","__repr__"):
        try: print("  ",str(getattr(s,k)()).replace("\n","\n     "))
        except Exception as e: print("  !!",k,type(e).__name__,str(e)[:200])
    try: s.compare()
    except Exception as e: print("   compare:",type(e).__name__,str(e)[:140])
    return m
show("KM",lambda:sp.KaplanMeier.fit(X))
show("from_params",lambda:sp.Weibull.from_params([10,2]))
show("MPS",lambda:sp.Weibull.fit(X,how="MPS"))
show("MSE",lambda:sp.Weibull.fit(X,how="MSE"))
show("MPP",lambda:sp.Weibull.fit(X,how="MPP"))
show("MOM",lambda:sp.Weibull.fit(X,how="MOM"))
show("fixed",lambda:sp.Weibull.fit(X,fixed={"beta":2.}))
show("offset",lambda:sp.Weibull.fit([14,17,19,22,25,40],offset=True))
show("lfp",lambda:sp.Weibull.fit(X+[16]*6,c=[0]*5+[1]*6,lfp=True))
show("one failure",lambda:sp.Weibull.fit([5]))
show("all censored",lambda:sp.Weibull.fit([5,6],c=[1,1]))
show("mixture",lambda:sp.MixtureModel.fit(np.r_[X,40,45,50,55,60],sp.Weibull,2) if hasattr(sp,"MixtureModel") else None)
show("Exponential tr no best",lambda:sp.Exponential.fit([7,8,9],tr=10))
show("LogNormal tr no best",lambda:sp.LogNormal.fit([7,8,9,9.5,9.9],tr=10))
show("Normal tr no best",lambda:sp.Normal.fit([1,1,1,9,9,9],tl=0,tr=10))
show("Normal late no best",lambda:sp.Normal.fit([1.1,1.2,3,9],tl=1))
show("Weibull late none",lambda:sp.Weibull.fit([1.5,2.5,30.0],c=[0,0,1],tl=[1,2,1]))
show("Weibull wt",lambda:sp.Weibull.fit(X,w=[1000,2000,1000,500,1000]))
show("Weibull wt small",lambda:sp.Weibull.fit(X,w=[1e-3,2e-3,1e-3,5e-4,1e-3]))
show("n big",lambda:sp.Weibull.fit(X,n=[10**6]*5))
m=show("three",lambda:sp.Weibull.fit(**THREE))
d=m.to_dict(); d.pop("optima"); show("three old file",lambda:type(m).from_dict(json.loads(json.dumps(d))))
m.params=np.array([30.,1.]); show("three changed",lambda:m); show("changed, saved, read",lambda:type(m).from_dict(json.loads(json.dumps(m.to_dict()))))
