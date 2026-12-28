import numpy as np,sys,pickle,warnings; warnings.simplefilter("ignore"); np.seterr(all="ignore")
import surpyval as s; from surpyval.utils import autograd_gamma_compat as ag, saddle_point as sp
from surpyval.univariate.parametric.distributions import _temme as T
r=np.random.default_rng(5); out=[]
for i in range(300):
    n=int(r.integers(1,300)); b=r.uniform(.01,.9,(2*n)); v=[b[::2],b[::-1],b.reshape(2,n).T,np.asfortranarray(b.reshape(2,n)),b[:n].astype(np.float32),np.broadcast_to(b[:1],(n,))]
    p=(r.normal(),10**r.uniform(-2,1),r.normal()*10**r.uniform(-3,2),10**r.uniform(-8,3))
    for x in v:
        out+= [np.asarray(getattr(s.GeneralizedF,f)(x,*p)).tobytes() for f in("log_sf","log_ff","log_df")]
        out+= [ag.beta_cf(3.,x*9,x/2,400).tobytes(),sp.bd0(x,x[...]*1.1).tobytes(),np.asarray(T._sum(x-.5,.07)).tobytes(),np.asarray(T.h(x-.5)).tobytes(),s.Gamma.log_sf(x*300,150.,1.).tobytes()]
    x=b*5; c=(r.uniform(size=2*n)<.3).astype(int)
    if i<40:
        from surpyval.utils.surpyval_data import SurpyvalData
        d=SurpyvalData(x,c); out.append(np.float64(s.GeneralizedF._neg_ll_func(d,*p,0.,0.,1.)).tobytes())
pickle.dump(out,open(sys.argv[1],"wb"))
