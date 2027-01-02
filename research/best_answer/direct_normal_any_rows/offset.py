import sys, os; sys.path.insert(0, os.path.dirname(__file__)); from solver import *
from scipy.optimize import brentq
rng=np.random.default_rng(5)
x=np.sort(10+np.exp(3+.4*np.random.default_rng(1).normal(size=200)))
def prof(g,x):
    y=np.log(x-g); m=y.mean(); s=y.std(); return -len(x)*(np.log(s)+LS+.5)-y.sum()
print("log-likelihood of 200 complete LogNormal ages, each offset with its own best mu and sigma")
for d in (30,10,3,1.77,1,.1,1e-3,1e-6,1e-12): print(f"  offset {d:g} below the first failure: {prof(x[0]-d,x):.3f}")
i=1e-300
print("  as the offset reaches it: n=200, x1-g=1e-300:",round(-200*(np.log(np.r_[np.log(i),np.log(x[1:]-x[0])].std())+LS+.5)-np.log(i)-np.log(x[1:]-x[0]).sum(),1))
def slope(g,x):
    q=1/(x-g); y=np.log(x-g); m=y.mean(); return q.sum()+((y-m)@q)/y.var()
def direct(x):
    r=x[-1]-x[0]; w=np.r_[np.geomspace(1e4,1e-3,29)]*r; S_=[slope(x[0]-d,x) for d in w]; n=29
    for a,b,sa,sb in zip(w,w[1:],S_,S_[1:]):
        if sa>0>=sb: g=brentq(slope,x[0]-a,x[0]-b,args=(x,),xtol=1e-12,rtol=1e-14); return g,prof(g,x)
    return None
same=hi=lo=nop=0; ts=tn=0; odd=[]
for k in range(120):
    N=int(rng.choice([10,30,200])); z=10+np.exp(3+.4*rng.normal(size=N)); z.sort()
    t=time.perf_counter(); 
    try: m=sp.LogNormal.fit(z,offset=True); f=-m.neg_ll(); lab=m.maximum
    except Exception as e: f=None; lab=type(e).__name__
    ts+=time.perf_counter()-t; t=time.perf_counter(); d=direct(z); tn+=time.perf_counter()-t
    if d is None or f is None: nop+=1; odd.append((k,N,lab,f,d)); continue
    if abs(d[1]-f)<1e-6: same+=1
    elif d[1]>f: hi+=1; odd.append((k,N,lab,f,d))
    else: lo+=1; odd.append((k,N,lab,f,d))
print("120 complete samples with an offset: same",same,"trial higher",hi,"trial lower",lo,"no ordinary peak in one of them",nop,"; ms",round(1e3*ts/120,1),round(1e3*tn/120,2))
for o in odd[:8]: print(o)
