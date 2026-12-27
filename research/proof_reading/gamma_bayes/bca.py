import numpy as np, warnings; warnings.simplefilter("ignore")
from surpyval.degradation import GammaProcess
y=np.array([[0,2,2,4,6,6,8],[0,2,4,4,6,6,8],[0,2,2,4,6,8,10],[0,2,4,7,8,8,10]],float)
x=np.tile(np.arange(0.,70.,10.),4); i=np.repeat(np.arange(4),7)
m=GammaProcess.fit(x,y.ravel(),i,100.,y0=0.); print("sf %.16g"%m.sf([450.])[0])
for k in ("bca","bootstrap"): print(k,m.cb([450.],on="sf",method=k,random_state=1,n_boot=60))
# the refits of whole units, counted by hand (every multiset of the 4 units)
import itertools
v=[]
for c in itertools.product(range(4),repeat=4):
    X=x
    try: v.append(float(GammaProcess.fit(X,y[list(c)].ravel(),i,100.,y0=0.).sf([450.])[0]))
    except ValueError: v.append(np.nan)
v=np.array(v); e=float(m.sf([450.])[0]); t=abs(v-e)<1e-10
print("of 256 resamples",t.sum(),"are the estimate; below by the last digits",(v[t]<e).sum(),"above",(v[t]>e).sum(),"clearly below",((v<e)&~t).sum(), "exactly equal",(v==e).sum())
