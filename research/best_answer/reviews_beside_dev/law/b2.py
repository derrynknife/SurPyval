from shift import *
import copy,pickle,time
out=lambda *a: print(*a,flush=True)
# 1 one function at a time: is a fit's params the argmax of the law's own neg_ll, and never verified
out("== one function changed at a time")
from scipy.optimize import minimize
for name in ("Exponential","Normal","LogNormal","InverseGaussian","Weibull"):
    g,inv=F[name]
    for fn in LAWF:
        if not hasattr(getattr(sp,name),fn): continue
        for d,kw in (("exact",dict(x=X)),("cens",dict(x=X,c=C)),("late",dict(x=X,c=C,tl=X*.3))):
            D=shifted(name,g,only=[fn])
            try: m=D.fit(**kw)
            except Exception as e: out(name,fn,d,"!",str(e)[:120]); continue
            f=lambda q:(lambda v:v if np.isfinite(v) else 1e9)(-float(m.log_likelihood_at(np.exp(q) if name!='Normal' else np.r_[q[0],np.exp(q[1])])))
            p=np.asarray(m.params,float); q0=np.log(p) if name!="Normal" else np.r_[p[0],np.log(p[1])]
            try: b=min(minimize(f,q0+j,method="Nelder-Mead",options=dict(xatol=1e-7,fatol=1e-10)).fun for j in (0,.3,-.3)); gap=m.neg_ll()-b
            except Exception as e: gap=str(e)[:60]
            if isinstance(gap,str) or gap>1e-5 or m.maximum=="verified" or m.optimizer=="closed-form": out(name,fn,d,"gap",gap,m.maximum,m.optimizer)
out("== functions put on afterwards")
fam=sp.Exponential; LAWF=[n for n in LAWF if hasattr(fam,n)]
obj=same("Exponential","Late1"); 
for n in LAWF: setattr(obj,n,(lambda f: lambda x,r: f(x,r+.02))(getattr(fam,n)))
m=obj.fit(X); out("on the object: want",fam.fit(X).params-.02,"got",m.params,m.maximum,m.optimizer)
cl=same("Exponential","Late2")
for n in LAWF: setattr(type(cl),n,(lambda f: lambda self,x,r: f(x,r+.02))(getattr(fam,n)))
m=cl.fit(X); out("on the class: want",fam.fit(X).params-.02,"got",m.params,m.maximum,m.optimizer)
class Init(type(fam)):
    def __init__(self,name): super().__init__(name); self.sf=lambda x,r: fam.sf(x,r+.02); self.df=lambda x,r: fam.df(x,r+.02); self.log_df=lambda x,r: fam.log_df(x,r+.02)
Init.__module__="users"; m=Init("Init").fit(X); out("in __init__: got",m.params,m.maximum,m.optimizer)
out("== pickle, copy, dict")
D=shifted("Exponential",g,cname="PickMe"); m=D.fit(X)
for n,f in (("copy",lambda:copy.copy(D)),("deepcopy",lambda:copy.deepcopy(D)),("deepcopy model",lambda:copy.deepcopy(m).dist)):
    try: k=f(); out(n,k.fit(X).params,k.fit(X).maximum)
    except Exception as e: out(n,"!",str(e)[:120])
try: q=type(m).from_dict(json.loads(json.dumps(m.to_dict()))); out("dict round trip",q.params,"sf",q.sf(5.),"was",m.sf(5.))
except Exception as e: out("to_dict !",str(e)[:220])
