"""A law changed only on a class whose own formulas are written by the user, a discrete law, and draws."""
from shift import *; warnings.simplefilter("ignore")
import scipy.stats as st
D=shifted("Exponential",F["Exponential"][0]); np.random.seed(5)
for n in ("Exponential","Normal","Weibull","LogNormal","Gamma"):
    g,inv=F[n]; D=shifted(n,g); m=D.fit(X); np.random.seed(5); d=np.asarray(m.random(4000)); print(n,"draws beside its own ff: p %.3f"%st.kstest(d,lambda t:np.asarray(m.ff(t))).pvalue, "isf",np.allclose(D.isf(.2,*m.params),D.qf(.8,*m.params)))
class Own(type(sp.Exponential)):
    def hf(self,x,r): return sp.Exponential.hf(x,r+.02)
    def Hf(self,x,r): return sp.Exponential.Hf(x,r+.02)
    def sf(self,x,r): return sp.Exponential.sf(x,r+.02)
    def ff(self,x,r): return sp.Exponential.ff(x,r+.02)
    def df(self,x,r): return sp.Exponential.df(x,r+.02)
    def log_df(self,x,r): return sp.Exponential.log_df(x,r+.02)
    def qf(self,u,r): return sp.Exponential.qf(u,r+.02)
    def _closed_form_mle(self,data): return None
Own.__module__="users"; o=Own("Own"); m=o.fit(X); print("own qf kept",m.qf(.5),np.log(2)/(m.params[0]+.02),m.maximum,m.mean(),1/(m.params[0]+.02))
try: G=shifted("Geometric",lambda p:(p*.5,),only=[n for n in LAWF if hasattr(sp.Geometric,n)]); m=G.fit(np.ceil(X)); f=sp.Geometric.fit(np.ceil(X)); print("discrete",m.params,f.params,m.sf(5),f.sf(5),"mean",m.mean(),f.mean(),m.maximum)
except Exception as e: print("geom",type(e).__name__,str(e)[:200])
from surpyval.recurrent import *
XR=np.concatenate([np.sort(np.round(np.random.default_rng(k).random(7)**.8*60,1)).tolist()+[60.] for k in range(3)]); I=np.repeat(np.arange(3),8); CC=np.tile([0]*7+[1],3)
H=type(HPP)
C2=type("Mine",(H,),{n:(lambda f:lambda self,x,r:f(x,r+.02))(getattr(HPP,n)) for n in ("cif","iif","log_iif") if hasattr(HPP,n)}); C2.__module__="users"
m=C2().fit(XR,I,CC); a=HPP.fit(XR,I,CC); print("HPP",m.params,a.params-.02,"inv_cif",m.inv_cif([1.,5.]),a.inv_cif([1.,5.]),"exact ->",val(lambda:m.iif_cb([10.],method="exact")),"to_dict",m.to_dict().get("dist"),m.to_dict().get("name"))
from surpyval import from_json
try: from_json(m.to_json()); print("READ BACK as HPP?")
except Exception as e: print("read back refused:",str(e)[:200])
