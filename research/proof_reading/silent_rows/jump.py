"""A user's regression class on sp.Weibull with a hazard already met at age 0: the units running at 0 tell of it."""
import copy,warnings,numpy as np,autograd.numpy as anp,surpyval as sp
warnings.simplefilter("ignore"); T=type(sp.WeibullPH)
class Jump(T):
    def Hf(self,x,Z,*p): return (.4+sp.Weibull.Hf(x,*p[:2]))*anp.exp(anp.dot(Z,anp.array(p[2:])))
    def hf(self,x,Z,*p): return sp.Weibull.hf(x,*p[:2])*anp.exp(anp.dot(Z,anp.array(p[2:])))
    def log_hf(self,x,Z,*p): return anp.log(self.hf(x,Z,*p))
    def sf(self,x,Z,*p): return anp.exp(-self.Hf(x,Z,*p))
    def log_sf(self,x,Z,*p): return -self.Hf(x,Z,*p)
    def df(self,x,Z,*p): return self.hf(x,Z,*p)*self.sf(x,Z,*p)
    def log_df(self,x,Z,*p): return self.log_hf(x,Z,*p)-self.Hf(x,Z,*p)
f=copy.copy(sp.WeibullPH); f.__class__=Jump
for i in range(4):
    r=np.random.default_rng([20461226,7,i]); n=30; Z=r.normal(size=(n,1)); x=5*r.weibull(1.5,n)+.01; c=np.zeros(n,int); x[:8]=0; c[:8]=1
    m=f.fit(x,Z=Z,c=c,center=True); own=-float(np.sum(np.where(c==0,f.log_hf(np.where(x>0,x,1),Z-m.center,*m.params),0)-f.Hf(x,Z-m.center,*m.params)))
    print(i,m.maximum,np.round(m.params,4),"neg_ll",round(float(m.neg_ll()),4),"by its own formula",round(own,4))
