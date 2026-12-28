"""pieces_across on rates that begin as a power of the age at 0, or change size inside a window, with the known sum: the error, and the points asked for."""
import numpy as np,mpmath as mp,collections,warnings; warnings.simplefilter("ignore")
from surpyval.univariate.parametric import _rate_across as R
r=np.random.default_rng([281227,1]); mp.mp.dps=40; W=collections.defaultdict(list)
for i in range(3000):
    kind=("t^p","t^p(1-t)^q","t^p e^at","log")[i%4]; noise=(0,1e-13,1e-10,1e-8,3e-7)[i//4%5]; p=float(r.choice([-.95,-.9,-.7,-.5,-.2,.01,.1,.3,.5,.9,1.3,1.5,2.5,3.7,7.2])); q=float(r.choice([-.5,.3,2.2])); a=float(r.uniform(-60,30)); hi=10**r.uniform(-9,3); lo=0. if i%3 else hi*10**r.uniform(-14,-1); x0=mp.mpf(lo)/mp.mpf(hi)
    if kind=="t^p": f=lambda u:u**p; true=(1-x0**(p+1))/(mp.mpf(p)+1)
    elif kind=="t^p(1-t)^q": f=lambda u:u**p*(1-u)**q; true=mp.betainc(p+1,q+1,x0,1)
    elif kind=="t^p e^at": f=lambda u:u**p*np.exp(a*u); true=mp.quad(lambda u:u**mp.mpf(p)*mp.exp(a*u),[x0,x0+(1-x0)*mp.mpf(10)**-12,x0+(1-x0)*mp.mpf(10)**-6,x0+(1-x0)/1000,x0+(1-x0)/20,x0+(1-x0)/3,1])
    else: f=lambda u:-np.log(u)+1e-9; true=mp.quad(lambda u:-mp.log(u)+mp.mpf(1e-9),[x0,x0+(1-x0)*mp.mpf(10)**-9,x0+(1-x0)/1000,1])
    n=[0]
    def rate(t,by):
        u=np.asarray(t,float)/hi; n[0]+=u.size; h=np.modf(np.abs(np.sin(u*1e9))*1e6)[0]*2-1; return f(u)*(1+noise*h)/hi
    try: pieces,values,ok=R.pieces_across(np.array([lo]),np.array([hi]),np.array([0]),rate,False)
    except Exception as e: W[kind,noise,"raises "+type(e).__name__].append((0,0,p)); continue
    W[kind,noise].append((abs(float(np.sum(values)/true-1)),n[0],p,lo==0))
for k,v in sorted(W.items(),key=str): e=max(v); print(k,"n",len(v),"worst %.1e at p=%g zero=%s"%(e[0],e[2],e[-1]),"median %.1e"%np.median([a[0] for a in v]),"points",sum(a[1] for a in v))
