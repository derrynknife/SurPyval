import surpyval as sp,json,warnings,copy,pickle,numpy as np
from surpyval.utils.maximum_check import MaximumCheck
import autograd.numpy as anp
warnings.simplefilter('ignore'); X=[4,7,9,12,15,3.3]
def lab(m): d=m.to_dict(); return d.get('maximum'),d.get('maximum_gap') is not None
m=sp.Weibull.fit(X); print('plain',m.maximum,lab(m)); print('copy',lab(copy.deepcopy(m)),'pickle',lab(pickle.loads(pickle.dumps(m))),'json twice',lab(sp.from_json(sp.from_json(m.to_json()).to_json())))
u=[a for a in dir(m) if 'unit' in a or 'rescal' in a or 'scale' in a]; print(u)
for a in ('rescale','to_unit','convert_units','scaled'):
    if hasattr(m,a):
        for v in (24.,1/24):
            try: q=getattr(m,a)(v); print(a,q.maximum,lab(q))
            except Exception as e: print(a,str(e)[:80])
m.params=m.params*1.0; print('same values set again',m.maximum,lab(m))
m2=sp.Weibull.fit(X); m2.params=[1.,9.]; print('changed: model says',m2.maximum,'saved',lab(m2),'loaded',sp.from_dict(m2.to_dict()).maximum)
H=lambda x,a:x/a
for f in (dict(),):
    C=sp.CustomDistribution('MyExp',H,['a'],[(0,None)],(0,np.inf)); c=C.fit(X); print('custom',c.maximum,getattr(c,'maximum_gap',None)); 
    try: print(lab(c))
    except Exception as e: print('custom',str(e)[:200])
class W(type(sp.Weibull)): pass
w=W('Weibull'); 
try: c=w.fit(X); print('subclass',c.maximum,lab(c))
except Exception as e: print(type(e),str(e)[:200])
for b in (MaximumCheck.beaten([1,2],.3),MaximumCheck.beaten({'a':[1]},.3,'x')):
    k=sp.Weibull.fit(X,how='MSE') if 0 else sp.Weibull.fit(X); k._proof=b
    try: a=sp.from_json(k.to_json()); print(a._proof)
    except Exception as e: print('LOAD',type(e).__name__,str(e)[:300])
print(MaximumCheck.beaten(None,.3,'a law nearby is better'))
