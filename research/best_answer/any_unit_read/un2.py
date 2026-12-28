import warnings,copy,pickle,time,numpy as np,surpyval as sp; warnings.simplefilter("ignore"); print(sp.__file__)
from scipy.stats import t as T
X=np.array([6.9,8.4,5.1,4.8,6.6,6.7,2.8,2.7,7.1,7.7,7.6,5.4])
import autograd.numpy as anp
class Lap(type(sp.Logistic)):
    "a law of the user's own on the whole line, by the name of ours: twice as steep"
    def log_sf(self,x,mu,sigma): return super().log_sf(mu+2*(x-mu),mu,sigma)
    def log_ff(self,x,mu,sigma): return super().log_ff(mu+2*(x-mu),mu,sigma)
    def sf(self,x,mu,sigma): return super().sf(mu+2*(x-mu),mu,sigma)
    def ff(self,x,mu,sigma): return super().ff(mu+2*(x-mu),mu,sigma)
    def df(self,x,mu,sigma): return 2*super().df(mu+2*(x-mu),mu,sigma)
    def log_df(self,x,mu,sigma): return anp.log(2.)+super().log_df(mu+2*(x-mu),mu,sigma)
    def hf(self,x,mu,sigma): return self.df(x,mu,sigma)/self.sf(x,mu,sigma)
    def Hf(self,x,mu,sigma): return -self.log_sf(x,mu,sigma)
    def qf(self,p,mu,sigma): return mu+(super().qf(p,mu,sigma)-mu)/2
for name in("Logistic","Mine"):
    try: D=Lap(name)
    except Exception as e: print("make",e); continue
    for u in(1.,2.**-20):
        try:
            m=D.fit(X*u); print(name,"u",u,"params",m.params/u,"sigma lr",np.ravel(m.param_cb("sigma",method="lr"))/u,"q10",np.ravel(m.quantile_cb(.1,method="lr"))/u,"wald sigma",np.ravel(m.param_cb("sigma"))/u)
        except Exception as e: print(name,u,type(e).__name__,str(e)[:150])
u=2.**-20
m=sp.Normal.fit(np.r_[X,14,14,14,14]*u,c=[0]*12+[1]*4,lfp=True); 
a=np.ravel(m.quantile_cb(.1,method="lr"))/u; n=pickle.loads(pickle.dumps(m)); e=sp.Normal.from_dict(m.to_dict()) if hasattr(sp.Normal,"from_dict") else type(m).from_dict(m.to_dict()); d=copy.deepcopy(m)
print("copies",a,*[np.ravel(k.quantile_cb(.1,method="lr"))/u for k in(n,d)],"kept in the pickle:",[k for k in n.__dict__ if k.startswith("_lr")])
try: P=sp.PromotionTimeCure
except Exception: P=None
for kw in(dict(lfp_p=.9),dict(lfp_p=.6)):
    w=m.with_params(m.params,**kw); print("with",kw,"carried:",[k for k in w.__dict__ if k.startswith("_lr")][:4])
    try: print(np.ravel(w.quantile_cb(.1,method="lr"))/u)
    except Exception as x: print(type(x).__name__,str(x)[:120])
m.lfp_p=.5
try: print("lfp_p changed by hand:",np.ravel(m.quantile_cb(.1,method="lr"))/u)
except Exception as x: print(type(x).__name__,str(x)[:120])
