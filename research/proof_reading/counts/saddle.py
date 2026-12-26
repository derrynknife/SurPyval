"""to_the_top from many starts, not only from member_above's: does it ever end at a saddle that is higher than the start?"""
import warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
from autograd import hessian; import autograd.numpy as ag
from surpyval.univariate.parametric import _negative_binomial_windows as W
n=bad=mv=same=0
for i in range(60):
    r=np.random.default_rng([20461235,i]); k=int(r.integers(4,15)); x=r.negative_binomial(3,.4,k)+1.; tl=np.where(r.random(k)<.5,np.minimum(x-1,r.integers(0,6,k)),0.); tr=np.where(r.random(k)<.4,x+r.integers(0,12,k),np.inf)
    d=sp.SurpyvalData(x,tl=np.where(tl>0,tl,-np.inf),tr=tr); f=lambda t:sp.NegativeBinomial._neg_ll_func(d,ag.exp(t[0]),1/(1+ag.exp(-t[1])),0.,0.,1.)
    for _ in range(8):
        p=np.array([np.exp(r.normal(1,1.5)),r.uniform(.05,.95)]); q=W.to_the_top(sp.NegativeBinomial,d,p); n+=1
        if np.array_equal(p,q): same+=1; continue
        t=np.array([np.log(q[0]),np.log(q[1])-np.log1p(-q[1])]); e=np.linalg.eigvalsh(hessian(f)(t)); mv+=1; bad+=min(e)<-1e-7
        if min(e)<-1e-7 and bad<4: print(i,p,q,e)
print("starts",n,"left",same,"moved",mv,"at a saddle",bad)
