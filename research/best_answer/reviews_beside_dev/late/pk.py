import copy,pickle,numpy as np,warnings,surpyval as sp; warnings.simplefilter("ignore")
from surpyval.univariate.regression.frailty._variance_proof import proven_name
from surpyval.univariate.regression.frailty.frailty_fitter import FrailtyFitter
r=np.random.default_rng(9120); g=np.repeat(np.arange(8),4); u=r.gamma(2,.5,8)[g]; x=10*(r.exponential(1,32)/u)**.6
w=copy.copy(sp.Weibull); W=sp.Weibull   # a law with a hump: H = Weibull's + 0.6(1-exp(-((t-9)/1)^2)) kind: put on the object
import autograd.numpy as anp
bump=lambda t:1.5*(anp.tanh((t-6.)/.5)+anp.tanh(12.)); dbump=lambda t:1.5/.5/anp.cosh((t-6.)/.5)**2
w.Hf=lambda t,a,b:W.Hf(t,a,b)*(1+bump(t)); w.hf=lambda t,a,b:W.hf(t,a,b)*(1+bump(t))+W.Hf(t,a,b)*dbump(t)
print("proven_name of a copy with functions of its own:",repr(proven_name(w)))
for n,d in (("Weibull",W),("copy changed",w)):
    m=FrailtyFitter.create(d,"gamma").fit(x,groups=g); print(n,m.params,-m._neg_ll,m.maximum,getattr(m,"maximum_gap",None),"exists",m.maximum_exists); print("   ",str(m.maximum_check()).split("Answer")[1].split("\n")[0])
for f in ("gamma","lognormal","inverse_gaussian","positive_stable"):
    for k,F in (("Weibull",lambda:FrailtyFitter.create(sp.Weibull,f).fit(x,groups=g)),("Cox",lambda:sp.CoxFrailty.fit(x,groups=g,family=f)),("late",lambda:FrailtyFitter.create(sp.Weibull,f).fit(x+1,groups=g,tl=np.r_[np.ones(20),np.zeros(12)]))):
        m=F(); q=pickle.loads(pickle.dumps(m)); a=(m.maximum,m.maximum_exists,str(m.maximum_check())); b=(q.maximum,q.maximum_exists,str(q.maximum_check())); print(f,k,a[:2],"same" if a==b else "DIFFERS %s"%(b[:2],))
