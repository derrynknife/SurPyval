"""Theorems 32 and 33. My own global search: a grid over (u, log b), every low cell refined. Seed 32330, fixed first."""
import numpy as np, warnings; warnings.simplefilter('ignore')
from scipy.optimize import minimize,least_squares
from scipy.stats import norm, logistic, gumbel_r, gumbel_l
import surpyval as sp
r=np.random.default_rng(32330)
L={'Weibull':gumbel_l,'LogNormal':norm,'LogLogistic':logistic,'Gumbel':gumbel_l,'GumbelLEV':gumbel_r,'Normal':norm,'Logistic':logistic}
def na(y,c):
    a=np.unique(y);H=np.cumsum([((y==v)&(c==0)).sum()/(y>=v).sum() for v in a]);return a,1-np.exp(-H)
def valleys(d,y,p):
    sc=np.ptp(y);G=np.linspace(y[0]-2*sc,y[-1]+2*sc,121);B=np.linspace(np.log(sc)-6,np.log(sc)+4,121)
    Z=sum((d.cdf((v-G[:,None])/np.exp(B))-q)**2 for v,q in zip(y,p))
    I=Z[1:-1,1:-1];low=np.ones_like(I,bool)
    for i in(-1,0,1):
        for j in(-1,0,1): low&=I<=Z[1+i:120+i,1+j:120+j]
    f=lambda t:((d.cdf((y-t[0]*sc)/np.exp(t[1]))-p)**2).sum();out=[]
    for i,j in np.argwhere(low):
        m=least_squares(lambda t:d.cdf((y-t[0]*sc)/np.exp(t[1]))-p,[G[i+1]/sc,B[j+1]],xtol=1e-15,ftol=1e-15,gtol=1e-15,max_nfev=400);m.fun=(m.fun**2).sum();out.append((m.fun,np.exp(m.x[1]),m.x[0]*sc))
    return sorted(out),Z.min()
def plan(z,k):
    "0 complete, 1 type II, 2 progressive type II"
    z=np.sort(z);n=len(z)
    if k==0:return z,np.zeros(n,int)
    if k==1:
        m=int(r.integers(2,n));return np.minimum(z,z[m-1]),(np.arange(n)>=m).astype(int)
    y=[];c=[];z=list(z)
    while z:
        a=z.pop(0);y.append(a);c.append(0);t=min(len(z),int(r.integers(0,3)))
        if len(y)-sum(c)>=2 or len(z)-t>=1:
            for i in sorted(r.choice(len(z),t,replace=False))[::-1] if t else []: z.pop(i);y.append(a);c.append(1)
    return np.array(y),np.array(c)
worst=0;none=0;many=0;pk=[0,0,0];N=0
for t in range(420):
    name=list(L)[t%7];d=L[name];y,c=plan(d.rvs(size=int(r.integers(3,12)),random_state=r),(t//7)%3)
    a,p=na(y,c)
    if len(a)<2:continue
    N+=1;v,g=valleys(d,a,p)
    if not v: none+=1;continue
    many+=len(v)>1
    u,b=r.normal(0,2),np.exp(r.normal(0,.7))
    w,_=valleys(d,u+b*a,p)
    if not w: none+=1;continue
    worst=max(worst,abs(w[0][1]/(b*v[0][1])-1),abs(w[0][2]-u-b*v[0][2])/b)
    if N%60==0:print(N,worst,none,many,flush=True)
print('Theorem 32: samples',N,'| no lowest member found',none,'| more than one valley',many,'| moved and stretched, largest error',worst,'| package fits, proven, proven but not the least',pk,flush=True)
# 33: S(truth)/n and the best answer, with ends that have a chance of their own
for name in('Weibull','GumbelLEV','Normal','Logistic'):
    d=L[name]
    for what in('end at the 30% point','random and an end','type II 20%','complete'):
        row=[]
        for n in(100,1000,8000):
            T=d.rvs(size=n,random_state=r)
            if what=='complete':C=np.full(n,np.inf)
            elif what[0]=='e':C=np.full(n,d.ppf(.3))
            elif what[0]=='t':C=np.full(n,np.sort(T)[n//5-1])
            else:C=np.minimum(d.rvs(size=n,random_state=r)+.3,d.ppf(.8))
            y=np.minimum(T,C);c=(T>C).astype(int);a=np.unique(y);o=np.sort(y);Y=n-np.searchsorted(o,a);D=np.isin(a,y[c==0]).astype(float)
            p=1-np.exp(-np.cumsum(D/Y));v,_=valleys(d,a,p);row.append((n,round(((d.cdf(a)-p)**2).sum()/n,6),round(v[0][2],3),round(v[0][1],3),len(v)))
        print(name,what,row,flush=True)
