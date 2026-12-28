import surpyval as sp, numpy as np, warnings; warnings.simplefilter("ignore")
print(sp.__file__)
from contextlib import nullcontext
try: from surpyval.univariate.parametric.fitters.direct_shape import by_a_search
except ImportError: by_a_search=nullcontext
def one(name,kw):
    m=getattr(sp,name).fit(**kw)
    try: C=m.covariance(); return m.optimizer,m.maximum,C.tolist(),np.linalg.eigvalsh(C).tolist()
    except ValueError as e: return m.optimizer,m.maximum,str(e)[:120], np.asarray(m._covariance).tolist()
for name,kw in [("GumbelLEV",dict(x=[-2.27,2.31],n=[1,3],w=[2.5,2.5])),("Weibull",dict(x=[4.18,9.28],n=[3,1],tl=[1.884,9.039],w=[1e4,1e4])),("Weibull",dict(x=[3,8.],w=[1,1.])),("Weibull",dict(x=[3,8.],w=[1,1.00001]))]:
    print(name,one(name,kw))
    with by_a_search(): print("  search",one(name,kw))
rng=np.random.default_rng(7); r={}
for k in range(400):
    x=np.round(np.sort(rng.weibull(2,2)*10+.1),2); n=rng.integers(1,4,2)
    if x[0]==x[1]: continue
    for f in("Weibull","Gumbel","GumbelLEV","Gompertz"):
        o=[]
        for cm in(nullcontext,by_a_search):
            try:
                with cm(): o.append("no" if isinstance(one(f,dict(x=x,n=n,w=[2.,2.]))[2],str) else "yes")
            except ValueError: o.append("refused")
        r[(f,*o)]=r.get((f,*o),0)+1
print(r)
