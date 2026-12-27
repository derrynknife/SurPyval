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
for fam,d in (("Weibull",{'x': [4.6, 5.1, 4.3, 3.4], 'c': [0, 1, 0, -1], 'n': [50, 50, 4, 50], 'tl': [1.32, 0.0, 2.27, 0.0], 'tr': [8.48, 10.38, 12.4, 11.39]}),("Gumbel",{'x': [1.9, 0.6, 0.2, -0.4], 'c': [0, 0, -1, 1], 'n': [1, 3, 2, 3], 'tl': [1.28, -inf, -0.36, -inf], 'tr': [7.51, 5.66, 2.42, inf]})):
    R=prep(fam,d); B=np.geomspace(1e-4,60,45); v=[top(R,mp.mpf(b))[0] for b in B]; s=[1 if v[i+1]>v[i] else -1 for i in range(44)]
    print(fam,[(round(float(B[i+1]),4)) for i in range(43) if s[i]>0>s[i+1]],"dips",[(round(float(B[i+1]),4)) for i in range(43) if s[i]<0<s[i+1]],[float(q) for q in v[:3]],float(max(v)))
print("best log k less log b at b, value:")
for b in (.05,.1,.1418,.17,.19,.25,.5,1.391,1.59):
    v,g=top(R,mp.mpf(b)); print(b,float(g),float(v))
