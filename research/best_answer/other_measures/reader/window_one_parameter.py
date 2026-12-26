# Theorems 25 and 26 against a plain search in 40 digits' worth of care: existence and number of peaks
import numpy as np,sys,collections
rng=np.random.default_rng(25); C=collections.Counter(); bad=0; two=None
g=np.geomspace(1e-5,3e2,6001)
def k(w): return np.log(-np.expm1(-g*w))
for q in range(4000):
    yl=rng.choice([0.,1.]); yr=rng.choice([np.inf,yl+3+rng.random()*4]); hi=min(yr,yl+8); n=int(rng.integers(1,6)); y=np.sort(yl+(hi-yl)*rng.beta(*rng.choice([.5,1,3],2),n)); y=np.where(rng.random(n)<.3,np.roll(y,1),y); y.sort()
    if y[0]-yl<1e-3 or hi-y[-1]<1e-3: continue
    run=yl+(hi-yl)*rng.random(int(rng.integers(0,4))); W=yr-yl; kW=k(W) if np.isfinite(W) else 0*g
    u=np.unique(y); e=np.r_[yl,u,yr]; val=0*g; mid=[]
    for a,b in zip(e,e[1:]): val+=-g*(a-yl)+(k(b-a) if np.isfinite(b) else 0)-kW; mid.append((a+b)/2)
    for a in y[np.r_[False,np.diff(y)==0]]: val+=np.log(g)-g*(a-yl)-kW; mid.append(a)
    for a in run: val+=-g*(a-yl)+(k(yr-a) if np.isfinite(yr) else 0)-kW; mid.append((a+yr)/2)
    # differences beyond rounding
    s=np.sign(np.where(np.abs(np.diff(val))<1e-11*(1+np.abs(val[1:])),0,np.diff(val))); s=s[s!=0]; peaks=int(np.sum((s[:-1]>0)&(s[1:]<0))); there=s[0]>0 and s[-1]<0
    want=True if np.isinf(yr) else np.mean(mid)<(yl+yr)/2
    if np.isfinite(yr) and abs(np.mean(mid)-(yl+yr)/2)<2e-3: continue
    C[bool(want),peaks]+=1; bad+=there!=want
print("window",dict(C),"differ",bad)
lam=np.geomspace(1e-4,20,20001); p=np.array([.4,.41]); y=np.array([1.,100.]); Sq=((1-np.exp(-lam[:,None]*y)-p)**2).sum(1); v=np.flatnonzero((Sq[1:-1]<Sq[:-2])&(Sq[1:-1]<Sq[2:]))+1; print("Exponential by least squares, ages 1 and 100, chances 0.4 and 0.41: valleys at",lam[v],Sq[v])
