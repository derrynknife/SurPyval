"""What the comparison with the family can miss, and what a changed object leaves behind."""
import warnings,copy,pickle,numpy as np,autograd.numpy as anp,surpyval as sp; warnings.simplefilter("ignore")
from surpyval.utils.aliases import is_own
W=sp.Weibull; r=np.random.default_rng([9721,1]); x=np.sort(9*r.weibull(1.7,40)); x=x[(x<6)|(x>7.5)]
bump=lambda t:.4*anp.where((t>6.1)&(t<7.4),1.,0.)
class One(type(W)):
    def hf(s,t,a,b): return b/a*(t/a)**(b-1)+bump(t)
def Hb(t): return .4*(anp.clip(t,6.1,7.4)-6.1)
class Two(One):
    def Hf(s,t,a,b): return (t/a)**b+Hb(t)
for L in (W,One("Mine"),Two("Mine")):
    try: m=L.fit(x); print(type(L).__name__,round(m.neg_ll(),4),m.params.round(4),m.maximum)
    except Exception as e: print(type(L).__name__,"refused",str(e)[:200])
class S(type(W)):
    def sf(s,t,a,b): return anp.exp(-(t/a)**b)
for nm,y in (("plain",x),("one far out",np.r_[x,90.])):
    for L in (W,S("Mine")):
        try: m=L.fit(y); print("sf alone",nm,round(m.neg_ll(),4),m.params.round(4),m.maximum)
        except Exception as e: print("sf alone",nm,"refused",str(e)[:160])
o=copy.copy(W); mem=W.fit(x); o.hf=lambda t,a,b:2*b/a*(t/a)**(b-1); o.Hf=lambda t,a,b:2*(t/a)**b
print(o.name,is_own(o),is_own(W),W.Hf(3.,2.,2.),o.Hf(3.,2.,2.),o.sf(3.,2.,2.),isinstance(o,type(W))); q=pickle.loads(pickle.dumps(copy.deepcopy(copy.copy(W)))); print(is_own(q))
del o.Hf
try: print("after del Hf",o.sf(3.,2.,2.))
except Exception as e: print("after del Hf refused",str(e)[:120])
del o.hf; print(o.name,is_own(o),o==W,type(o) is type(W))
m=o.fit(x); m.dist.Hf=lambda t,a,b:0*t+.1*t; print("changed under a model: sf",m.sf(3.),"o",is_own(o),"W",is_own(W))
from concurrent.futures import ThreadPoolExecutor
