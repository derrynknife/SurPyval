"""where_it_changes on rates whose sum over a window is known (mpmath), smooth, of two sizes, with a bump, and with rounding laid on."""
import numpy as np,mpmath as mp,collections,sys
from surpyval.univariate.parametric._rate_across import where_it_changes
r=np.random.default_rng([281226,3]); W=collections.defaultdict(float); mp.mp.dps=30; L=collections.Counter()
for i in range(1500):
    lo=10**r.uniform(-3,2); hi=lo*(1+10**r.uniform(-4,2)); kind=["power","exp","two","bump","step"][i%5]; noise=[0,1e-10,1e-8,3e-7][i//5%4]; k=r.uniform(-60,60); a=r.uniform(-300,300)/(hi-lo); s=10**r.uniform(-3,0); c=r.uniform(.05,.95)
    q=r.uniform(-1,1,200000)
    def u(t): return (np.asarray(t,float)-lo)/(hi-lo)
    F={"power":lambda t:(np.asarray(t)/lo)**k if abs(k*np.log(hi/lo))<600 else (np.asarray(t)/lo)**(1/ (1+abs(k))),"exp":lambda t:np.exp(a*(np.asarray(t)-lo)),"two":lambda t:1+1e5*np.exp(-u(t)/s),"bump":lambda t:1+50*np.exp(-((u(t)-c)/s)**2),"step":lambda t:1+30/(1+np.exp(-(u(t)-c)/s))}[kind]
    d=hi-lo
    if kind=="power":
        kk=k if abs(k*np.log(hi/lo))<600 else 1/(1+abs(k)); R=mp.mpf(hi)/lo; true=mp.mpf(lo)*(mp.log(R) if kk==-1 else (R**(kk+1)-1)/(kk+1))
    elif kind=="exp": true=mp.expm1(a*mp.mpf(d))/a
    elif kind=="two": true=d*(1+mp.mpf(1e5)*s*(1-mp.exp(-1/mp.mpf(s))))
    elif kind=="bump": true=d*(1+50*s*mp.sqrt(mp.pi)/2*(mp.erf((1-c)/mp.mpf(s))+mp.erf(c/mp.mpf(s))))
    else: true=d*(1+30*s*(mp.log1p(mp.exp((1-c)/mp.mpf(s)))-mp.log1p(mp.exp(-c/mp.mpf(s)))))
    n=[0]
    def rate(t,by): n[0]+=np.size(t); v=F(t); h=np.modf(np.abs(np.sin(np.asarray(t)*1e9))*1e6)[0]*2-1; return v*(1+noise*h)
    mid=np.sqrt(lo*hi); w=mid*np.log(hi/lo); out=np.array([float(F(mid)*w)])
    try: g=float(where_it_changes(out,np.array([lo]),np.array([hi]),np.array([0]),rate,True)[0])
    except Exception as e: L[type(e).__name__]+=1; continue
    e=float(abs(g/true-1)); W[kind,noise]=max(W[kind,noise],e); L[kind,noise]+=n[0]
for k in sorted(W): print(k,"worst error %.1e"%W[k],"points",L[k])
