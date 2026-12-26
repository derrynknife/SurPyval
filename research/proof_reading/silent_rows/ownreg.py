import copy,warnings,numpy as np,autograd.numpy as anp,surpyval as sp
from scipy.optimize import minimize
warnings.simplefilter("ignore")
T=type(sp.WeibullPH)
print([c.__name__ for c in T.__mro__],[k for k in dir(T) if k in("Hf","hf","sf","ff","df","log_sf","log_df","log_hf","neg_ll","_neg_ll","phi")])
def mult(Z,p): return (1+3*anp.sin(6*anp.dot(Z,anp.array(p)).reshape(-1))**2)
class Mine(T):
    "a hazard of the user's: many peaks in the coefficient"
    def Hf(self,x,Z,*p): return sp.Weibull.Hf(x,*p[:2])*mult(Z,p[2:])
    def hf(self,x,Z,*p): return sp.Weibull.hf(x,*p[:2])*mult(Z,p[2:])
    def log_hf(self,x,Z,*p): return anp.log(self.hf(x,Z,*p))
    def sf(self,x,Z,*p): return anp.exp(-self.Hf(x,Z,*p))
    def ff(self,x,Z,*p): return 1-self.sf(x,Z,*p)
    def df(self,x,Z,*p): return self.hf(x,Z,*p)*self.sf(x,Z,*p)
    def log_sf(self,x,Z,*p): return -self.Hf(x,Z,*p)
    def log_df(self,x,Z,*p): return self.log_hf(x,Z,*p)-self.Hf(x,Z,*p)
    def log_ff(self,x,Z,*p): return anp.log(self.ff(x,Z,*p))
def ll(q,x,Z,c,f):
    p=(np.exp(q[0]),np.exp(q[1]),q[2]); return -float(np.sum(np.where(c==0,f.log_hf(x,Z,*p),0)-f.Hf(x,Z,*p)))
f=copy.copy(sp.WeibullPH); f.__class__=Mine
for i in range(6):
    r=np.random.default_rng([20461226,99,i]); n=25; Z=r.normal(size=(n,1)); x=5*r.weibull(1.5,n)+.01; c=(r.random(n)<.2).astype(int)
    if i%2: x[-1]=0; c[-1]=1
    try: m=f.fit(x,Z=Z,c=c)
    except Exception as e: print(i,type(e).__name__,str(e)[:100]); continue
    best=min((minimize(ll,[np.log(5),.3,b],args=(x,Z,c,f),method="Nelder-Mead",options=dict(maxiter=2000)) for b in np.linspace(-6,6,41)),key=lambda o:o.fun)
    at=ll([np.log(m.params[0]),np.log(m.params[1]),m.params[2]],x,Z,c,f)
    print(i,m.maximum,m.maximum_gap,"nll",round(float(m.neg_ll()),5),"by its own formula",round(at,5),"best found",round(best.fun,5),np.round(m.params,3), getattr(m,"maximum_exists",None))
