import surpyval as sp,numpy as np,warnings,copy,time,json; warnings.simplefilter("ignore"); print(sp.__file__)
from autograd import numpy as anp
from surpyval import Distribution
r=np.random.default_rng(271226); x=np.sort(r.weibull(1.7,25)*9)
def say(t,m,k=None):
    k=m.maximum_check(); print(t,"|",getattr(m,"maximum",None),getattr(m,"maximum_exists",None),k.status,k.gap,k.region,k.theorem,"|",k.why[:120])
def tr(t,f):
    try: say(t,f())
    except Exception as e: print(t,type(e).__name__,str(e)[:200])
D=lambda nm,H,b,p:sp.Distribution(nm,H,p,b,(0,np.inf)) if True else None
try:
    mine=sp.CustomDistribution if hasattr(sp,"CustomDistribution") else sp.Distribution
    print(mine)
    tr("own two-hump",lambda:mine(name="Mine",fun=lambda x,*p:p[0]*x+anp.sin(p[0]*x)*.9,param_names=["l"],bounds=((0,None),),support=(0,np.inf)).fit(x,how="MPS"))
    tr("own named Exponential",lambda:mine(name="Exponential",fun=lambda x,*p:p[0]*x+anp.sin(p[0]*x)*.9,param_names=["failure_rate"],bounds=((0,None),),support=(0,np.inf)).fit(x,how="MPS"))
except Exception as e: print(repr(e))
class E2(type(sp.Exponential)):
    def Hf(self,x,l): return l*x+.9*anp.sin(l*x)
    def ff(self,x,l): return 1-anp.exp(-self.Hf(x,l))
    def sf(self,x,l): return anp.exp(-self.Hf(x,l))
    def log_df(self,x,l): return anp.log(l+.9*l*anp.cos(l*x))-self.Hf(x,l)
    def df(self,x,l): return anp.exp(self.log_df(x,l))
def cp(b,cls=None):
    e=copy.copy(b)
    if cls: e.__class__=cls
    return e
tr("subclass changed Exponential",lambda:cp(sp.Exponential,E2).fit(x,how="MPS"))
e=copy.copy(sp.Exponential); e.ff=lambda x,l:1-anp.exp(-(l*x+.9*anp.sin(l*x))); tr("instance ff changed Exponential",lambda:e.fit(x,how="MPS"))
e=copy.copy(sp.Rayleigh); e.ff=lambda x,l:1-anp.exp(-(x/l)**2-.5*anp.sin((x/l)**2)); tr("instance ff changed Rayleigh",lambda:e.fit(x,how="MPS"))
class W2(type(sp.Weibull)):
    def mean(self,a,b): return 2*a
Z=r.normal(size=(25,2)); W=copy.copy(sp.Weibull); W.__class__=W2
for how in("MOM","MPS"): tr("AFT changed Weibull "+how,lambda:sp.AFT(W).fit(x,Z,how=how))
w=copy.copy(sp.Weibull); w.ff=lambda x,a,b:1-anp.exp(-(x/a)**b*1.5)
for how in("MOM","MPS"): tr("AFT instance ff "+how,lambda:sp.AFT(w).fit(x,Z,how=how))
for f in(sp.WeibullAFT,sp.WeibullPH,sp.LogNormalAFT,sp.AFT(sp.LogLogistic)):
  for how in("MOM","MPS"):
    tr(f"{f} {how} aliased",lambda:f.fit(x,np.c_[Z,Z[:,0]],how=how)); tr("  const",lambda:f.fit(x,np.c_[Z,np.ones(25)],how=how)); tr("  2 units+1",lambda:f.fit([3.,5,9],[[0],[1],[2.]],how=how)); tr("  explained",lambda:f.fit([3.,5],[[0],[1]],how=how)); tr("  same age",lambda:f.fit([3.,3,3],[[0],[1],[2.]],how=how))
    tr("  c",lambda:f.fit(x,Z,c=[1]+[0]*24,how=how))
    tr("  weights",lambda:f.fit(x,Z,weights=np.linspace(.5,2,25),how=how))
    m=f.fit(x,Z,how=how); m.data; q=copy.deepcopy(m); q.data=copy.deepcopy(m.data); q.data.x=np.asarray(q.data.x)*2; say("  data doubled",q)
print(sp.WeibullAFT.fit(x,Z,how="MPS").maximum_check()); print(sp.WeibullPH.fit(x,Z,how="MOM").maximum_check()); print(sp.WeibullAFT.fit(x,Z,how="MPS"))
for D in(sp.Exponential,sp.Rayleigh,sp.Weibull):
    m=D.fit(x,how="MPS")
    try: print(D.name,"prior",type(sp.prior.from_model(m)).__name__)
    except Exception as z: print(D.name,"prior",str(z)[:110])
    print(D.name,"held", [ (sp.Weibull.fit(x,how="MPS",fixed={"beta":1.5}).maximum)]); m2=copy.deepcopy(m); m2.params=np.array(m.params)*1.2; print("changed params",m2.maximum,m2.maximum_check().status)
r=np.random.default_rng(3); n=100000; X=r.weibull(1.5,n)*5; Q=r.normal(size=(n,3))
for f in(sp.WeibullAFT,sp.LogNormalAFT):
  for how in("MOM","MPS"):
    t=time.time(); m=f.fit(X,Q,how=how); a=time.time()-t; t=time.time(); s=m.maximum_check().status; print("time",how,round(a,2),round(time.time()-t,2),s)
cr=sp.ParametricCompetingRisks.fit(x,["a","b"]*12+["a"],dist=sp.Exponential,how="MPS"); print("CR exp",cr.maximum,cr.maximum_check().status,[k.maximum for k in cr.models.values()])
