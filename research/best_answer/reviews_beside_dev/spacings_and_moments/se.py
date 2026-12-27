import numpy as np,surpyval as sp,sys,json
from surpyval.univariate.parametric.fitters.moments_proof import solution_exists as s
r=np.random.default_rng([271226,78]); o=[]
for i in range(6000):
    x=r.weibull(r.choice([.5,1.5,6]),int(r.integers(2,12)))*10.**r.uniform(-20,20)+r.choice([0,0,3]); x=np.round(x,2)+.01 if i%4==0 else x
    o.append(list(s(getattr(sp,str(r.choice(["Weibull","LogLogistic","LogNormal","Gamma","BirnbaumSaunders","Uniform","Exponential","Rayleigh"]))),x,bool(r.integers(2)))))
json.dump(o,open(sys.argv[1],"w"))
