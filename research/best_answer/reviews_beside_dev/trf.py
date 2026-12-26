import sys,numpy as np
from common import run; from surpyval import *
cases=[]; F={"WPH":WeibullPH,"EPH":ExponentialPH,"WAFT":WeibullAFT,"LNAFT":LogNormalAFT,"LLPO":LogisticPO}
for s in range(int(sys.argv[1])):
    r=np.random.default_rng([8150,s]); N=int(r.integers(5,40)); p=int(r.integers(1,4)); Z=np.column_stack([r.integers(0,2,N),r.normal(size=(N,2))])[:,:p]; x=10*(r.exponential(size=N)*np.exp(-Z@np.array([.6,.3,-.2])[:p]))**(1/r.choice([.8,2,4])); tl=np.where(r.random(N)<r.choice([.5,1]),x*r.uniform(.05,.95,N),0); c=np.where(r.random(N)<.25,1,0); c=np.where((r.random(N)<.15)&(c==0),-1,c); tr=np.where((r.random(N)<.3)&(c!=1),x*r.uniform(1.05,2,N),np.inf)
    for n,f in F.items(): cases.append((f"{s} {n} trunc p{p}",lambda f=f,x=x,Z=Z,c=c,tl=tl,tr=tr: f.fit(x,Z=Z,c=c,tl=tl,tr=tr)))
run(cases,sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
