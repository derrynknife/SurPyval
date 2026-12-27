import mpmath as mp,numpy as np
from numpy import inf
mp.mp.dps=60
def prep(fam,d):
    y=mp.log if fam=="Weibull" else (lambda v:v); R=[]
    for x,c,n,l,r in zip(d["x"],d["c"],d["n"],d["tl"],d["tr"]):
        F=lambda v:-mp.inf if (fam=="Weibull" and v==0) or v==-inf else mp.inf if v==inf else y(mp.mpf(repr(v)))
        lo=l if c==-1 else x; hi=r if c==1 else x; q=[F(float(v)) for v in(l,lo,hi,r)]; 
        R.append((*q,c==0,n))
    return R
def ll(R,b,s):
    k=mp.exp(s);H=lambda v:mp.mpf(0) if v==-mp.inf else mp.exp(b*v)/b; t=0
    for l,p,q,r,e,n in R:
        A,P=H(l),H(p); num=s+b*p-k*(P-A) if e else -k*(P-A)+(0 if q==mp.inf else mp.log(1-mp.exp(-k*(H(q)-P))))
        t+=n*(num-(0 if r==mp.inf else mp.log(1-mp.exp(-k*(H(r)-A)))))
    return t
def top(R,b):
    G=[mp.mpf(g) for g in np.linspace(-60,20,81)]; g0=mp.log(b)
    best=max(G,key=lambda g:ll(R,b,g+g0)); lo,hi=best-1,best+1
    for _ in range(150):
        a,c=lo+(hi-lo)*mp.mpf(".382"),lo+(hi-lo)*mp.mpf(".618")
        if ll(R,b,a+g0)<ll(R,b,c+g0): lo=a
        else: hi=c
    return ll(R,b,(lo+hi)/2+g0),best

D=[{'x': [-0.3, -1.4, 1.4, -0.3, 1.5, 1.3, -1.6, 0.4], 'c': [0, -1, 1, 0, -1, -1, 1, 0], 'n': [20000, 1, 1, 1, 4, 20000, 3, 50], 'tl': [-0.57, -3.46, -inf, -inf, -inf, -inf, -inf, -0.53], 'tr': [-0.21, -1.32, 1.51, -0.14, 1.81, 1.41, -1.54, 0.51]},{'x': [-0.8, 0.5, -1.3, -1.6], 'c': [1, -1, 1, -1], 'n': [3, 4, 4, 50], 'tl': [-inf, 0.34, -inf, -2.5], 'tr': [4.65, 2.04, inf, 0.1]},{'x': [-1.6, -1.4, 0.7, -2.9, -0.3, -0.9, -0.0, 0.1, -0.3], 'c': [-1, 1, -1, -1, 0, 0, 0, 0, -1], 'n': [20000, 2, 20000, 1000, 20000, 1, 4, 2, 1000], 'tl': [-6.6, -inf, -inf, -inf, -6.92, -3.59, -1.85, -0.78, -inf], 'tr': [-1.54, inf, inf, inf, 0.81, inf, 0.56, inf, inf]}]
for d in D:
    R=prep("Gumbel",d); B=np.geomspace(1e-3,60,60); q=[top(R,mp.mpf(b)) for b in B]; v=[z[0] for z in q]
    print([(round(float(B[i]),4),"best rate "+("0: a limit" if q[i][1]<-55 else "inside"),float(v[i])) for i in range(1,59) if v[i]>v[i-1] and v[i]>v[i+1]],flush=True)
