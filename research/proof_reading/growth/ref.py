from common import *
from common import _v
from surpyval.recurrent import InflectionS
import surpyval
e=np.linspace(0,1,7); n=[0,2,0,1,4,4]
s=Sample([dict(start=0.,end=1.,x=[],counts=[(e[j],e[j+1],n[j]) for j in range(6)])])
try: m=InflectionS.fit(**s.args()); print("fitted",m.params,-m.neg_ll(),m.maximum)
except Exception as x: print(type(x).__name__,x)
import mpmath as mp; mp.mp.dps=40
def LL(b,psi):
    F=lambda t:(1-mp.exp(-b*t))/(1+psi*mp.exp(-b*t))
    N=sum(n); a=N/F(mp.mpf(1)); v=mp.mpf(0)
    for j in range(6):
        d=a*(F(mp.mpf(j+1)/6)-F(mp.mpf(j)/6)); v+= -d+(n[j]*mp.log(d)-mp.loggamma(n[j]+1) if n[j] else 0)
    return v,a
v,a=LL(mp.mpf(2.984614671),mp.expm1(mp.mpf(5.816288127))); print("interior",mp.nstr(v,12),"a",mp.nstr(a,8))
g=lambda b:LL(mp.mpf(b),mp.mpf(10)**60)[0]; bs=np.linspace(1.5,4,251); k=int(np.argmax([float(g(b)) for b in bs])); print("exponentially rising limit",mp.nstr(g(bs[k]),12),bs[k])
