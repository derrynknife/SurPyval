import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
from laws import my_process
r=np.random.default_rng(2026); t=np.sort(np.round(r.random(24)*30,2)); T=31.
# bounded process: iif=(1+b x/(1+x))/a ; a is profiled out: a=Lambda1/n
B=np.r_[0,10.**np.linspace(-3,12,61)]
for c1 in (1,):
  for R in 10.**np.arange(-6,13,2.):
    best=-np.inf
    for tau in np.unique(np.r_[t,np.nextafter(t,0),(t[1:]+t[:-1])/2]):
        if not t[2]<=tau<=t[-3]: continue
        k=lambda x: np.where(x<=tau,x,tau+R*(x-tau)); rate=np.where(t<=tau,1.,R)
        u=k(t); U=float(k(np.array([T]))[0])
        for b in B:
            L=U+b*(U-np.log1p(U)); v=np.log(rate*(1+b*u/(1+u))).sum()-24*np.log(L/24)-24; best=max(best,v)
    print("ratio %.0e highest %.4f"%(R,best))
D=my_process("GoelOkumoto"); x=np.sort(np.round(r.random(12)*30,2))
for q in (D,sp.GoelOkumoto):
    try: print(q.fit(np.r_[x,31],c=[0]*12+[1]).params)
    except Exception as e: print(type(e).__name__,str(e)[:180])
print(x.mean())
g=lambda a,b: float(np.log(D.iif(x,a,b)).sum()-D.cif(31.,a,b))
for b in 10.**np.linspace(-8,1,19): print("b %.1e"%b, round(max(g(a,b) for a in 10.**np.linspace(-3,10,1301)),5),end="; ")
