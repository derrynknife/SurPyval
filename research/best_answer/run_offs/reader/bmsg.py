import sys,warnings,numpy as np,surpyval as sp; sys.path.insert(0,"../wt"); from back import data,L; D=dict(L)
for s,n in ((35,"WPH"),(425,"GumPH"),(99,"WPH"),(1760,"ExpPH")):
    k,_=data(s)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); m=D[n].fit(**k)
        print(s,n,m.maximum,"other_peaks",getattr(m,"other_peaks",None),[str(q.message)[:400] for q in w]); 
        try: print(str(m.maximum_check())[:700])
        except Exception as e: print(type(e).__name__,str(e)[:200])
class Weibull_(type(sp.Weibull)): pass
class Exponential_(type(sp.Exponential)): pass
for c in (Weibull_,Exponential_):
    try: own=c("Mine") if c is None else c.__new__(c); own.__dict__.update((sp.Weibull if c is Weibull_ else sp.Exponential).__dict__)
    except Exception as e: print(e); continue
    k,_=data(35 if c is Weibull_ else 1760)
    from surpyval.univariate.regression import _rare_groups as G
    sd=sp.SurpyvalData(x=k["x"],c=k["c"],n=k["n"],tr=k["tr"]); sd.add_covariates(k["Z"])
    calls=[]; o=G.better_answer; import surpyval.univariate.regression._fit_skeleton as F
    F.better_answer=lambda *a,**q:(calls.append(o(*a,**q) is not None),o(*a,**q))[1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try: m=sp.PH(own).fit(**k); print("own",c.__name__,m.maximum,-m.neg_ll(),"ways asked, found:",calls)
        except Exception as e: print("own",c.__name__,type(e).__name__,str(e)[:200],calls)
    F.better_answer=o
