import warnings,time; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
r=np.random.default_rng(7); life=10*r.weibull(.25,60); look=10**r.uniform(-1,2.5,60); c=np.where(life<look,-1,1); m=sp.Gompertz.fit(look,c=c); t=time.time(); print(m.params,m.maximum,m.cb([5.,50.],method="bootstrap",n_boot=100,random_state=1).round(5).tolist(),round(time.time()-t,2))
