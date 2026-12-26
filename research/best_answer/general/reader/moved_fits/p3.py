import sys; sys.argv=["move.py","x","0","0"]
exec(open("move.py").read())
import numpy as np
s=29; r,sh,x,c,Z,g=data(s); m=int(r.integers(3,8)); i=np.repeat(np.arange(m),5); t=np.tile(np.arange(5.),m)+np.round(r.random(5*m)*.4,2)
for k in (2,3):
    st=r.integers(0,k,5*m)
T=[(0,1),(1,2),(2,0),(1,0)]
M=sp.PanelMultiState.fit(i=i,x=t,s=st,transitions=T); print(sp.__file__.split("/")[-3],M.maximum,M.params,-M.neg_ll() if callable(M.neg_ll) else M.neg_ll, getattr(M,"maximum_exists",None))
from scipy.linalg import expm
def ll(p):
    Q=np.zeros((3,3))
    for (a,b),v in zip(T0,p): Q[a,b]=v
    Q-=np.diag(Q.sum(1)); o=0
    for u in np.unique(i):
        q=i==u; tt,ss=t[q],st[q]
        for j in range(4): o+=np.log(expm(Q*(tt[j+1]-tt[j]))[ss[j],ss[j+1]])
    return o
T0=getattr(M,"transitions",T); print(T0); T0=[(0,1),(1,0),(1,2),(2,0)] if not isinstance(T0,list) else T0
for p in ([4.194,5.599,5.597,1.8e-5],[15.413,17.834,17.834,2.716]): print(p,ll(p))
from scipy.optimize import minimize
b=None
for q in range(25):
    u=minimize(lambda v:-ll(np.exp(np.clip(v,-20,8))),np.random.default_rng(q).normal(size=4)*1.5,method="Nelder-Mead",options=dict(maxiter=1500)); b=u if b is None or u.fun<b.fun else b
print("best seen",-b.fun,np.exp(b.x))
