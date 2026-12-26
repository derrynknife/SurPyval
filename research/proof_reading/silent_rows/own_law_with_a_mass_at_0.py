"""A law of the user's own with a mass at 0 (F(0) = 1 - exp(-a)): a unit running at 0 tells of a."""
import numpy as np, warnings, surpyval as sp, inspect; warnings.simplefilter("ignore")
print([n for n in dir(sp) if "istribution" in n])
import autograd.numpy as anp
D=sp.CustomDistribution("Jump",lambda x,a,b:a+b*x,["a","b"],((0,None),(0,None)),(0,np.inf))
r=np.random.default_rng(1); x=np.where(r.random(80)<.4,1e-9,0)+0.; x=r.exponential(2,40)+.01
L=np.zeros(20)   # 20 found failed by 0.01, 40 later failures, 60 still running at 0
X=np.r_[x,np.full(20,.01),np.zeros(60)]; c=np.r_[np.zeros(40,int),-np.ones(20,int),np.ones(60,int)]
for k in (60,120):
    m=D.fit(X[:k],c=c[:k]); print("with" if k==120 else "without","the 60 running at 0:",m.params,m.maximum,"nll",m.neg_ll())
