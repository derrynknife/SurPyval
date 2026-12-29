"""Is every law of the package's own its own, before and after it is used, copied, renamed, sent away and read back?"""
import copy, pickle, warnings, gc; import numpy as np, surpyval as sp
warnings.simplefilter("ignore")
from surpyval.utils import own_law as O
from surpyval.utils.aliases import is_own, own_name, canonical_name
laws={n:v for n,v in vars(sp).items() if O.is_a_law(v)}
print(len(laws),"laws; not own:",[n for n,v in laws.items() if not is_own(v)])
x=np.array([.1,.3,.4,.55,.62,.7,.8]); X=np.array([1.,2,2,3,4,6,9])
import surpyval.univariate.parametric.parametric_fitter as pf
seen=[]; orig=O._is_unchanged
def spy(obj):
    r=orig(obj)
    if not r and O._ours(type(obj)): seen.append((type(obj).__name__,getattr(obj,"name",None),sorted(set(vars(obj))-set(vars(O.as_made(type(obj)) or obj)))))
    return r
O._is_unchanged=spy
n=0
for name,B in laws.items():
    for how in ("MLE","MPP","MSE","MOM","MPS"):
        for d in (x,X):
            try: m=B.fit(d,how=how); n+=1; is_own(m.dist)
            except Exception: pass
    for kw in (dict(c=[0,0,1,0,0,1,1]),dict(tl=np.full(7,.05)),dict(tr=np.full(7,30.)),dict(offset=True),dict(zi=True),dict(lfp=True)):
        try: m=B.fit(x,**kw); n+=1; m.cb(x[:2]); is_own(m.dist)
        except Exception: pass
    c=copy.copy(B); d=copy.deepcopy(B)
    try: p=pickle.loads(pickle.dumps(B))
    except Exception as e: p=B; print(name,"pickle",e)
    c.name="Life"
    if not all(map(is_own,(c,d,p))): print(name,"copy/deepcopy/pickle",is_own(c),is_own(d),is_own(p))
print(n,"fits; after them not own:",[n for n,v in laws.items() if not is_own(v)])
Z=np.array([0,1.,0,1,1,0,1])[:,None]
for F in ("PH","AFT","PO","AH","AL","GeneralLogLinear"):
    for b in ("Weibull","LogNormal","Exponential","Gumbel","Gamma"):
        if hasattr(sp,F):
            try: getattr(sp,F)(getattr(sp,b)).fit(X,Z=Z); n+=1
            except Exception: pass
for f in (lambda:sp.MixtureModel(dist=sp.Weibull,m=2).fit(np.r_[X,X*9]),lambda:sp.Discretize(sp.Weibull).fit(X),lambda:sp.PromotionTime(sp.Weibull).fit(X),lambda:sp.Weibull.fit_bayes(X)):
    try: f(); n+=1
    except Exception as e: print(type(e).__name__,str(e)[:90])
from collections import Counter
print("objects of the package's classes that were taken for a user's while all this ran:"); print(Counter(map(str,seen)).most_common(20))
