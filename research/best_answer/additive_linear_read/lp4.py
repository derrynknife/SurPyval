# the record's lines: examples as they are; and A15 by numbers
import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
for s in ("sp.ExponentialAH.fit([4, 7], Z=[[0], [1]])","sp.AH(sp.Rayleigh).fit([4, 7], Z=[[0], [1]])","sp.ExponentialAH.fit([4, 7, 9], Z=[[0], [0], [1]], c=[0, 0, -1])","sp.ExponentialAH.fit([4,5,7], Z=[[0],[0],[1]], tr=20)","sp.AH(sp.Rayleigh).fit([4,5,7,9], Z=[[0],[0],[1],[1]], tr=30)"):
    try: m=eval(s); q=m.maximum_check(); print(s,m.params,m.maximum,q.status,q.theorem,q.exists_theorem)
    except Exception as e: print(s,type(e).__name__)
r=np.random.default_rng(115); w=-9
for _ in range(20000):
    D=10**r.uniform(-1,1); d=D*r.uniform(.01,1); u=10**r.uniform(-2,1); f=lambda t:-(t/(2*np.sinh(u*t/2)))**2; w=max(w,f(d)-f(D))
print("A15: largest second derivative",w)
