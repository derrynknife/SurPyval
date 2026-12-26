# Theorem 20's B against the code's, and a refusal where a point is above B. One event per system at its end, watched from 0, a power law, gamma frailty.
# With v = log(end), L depends on the spread of v only by a shift of m log(spread): the same data drawn together keep L - B.
import warnings,numpy as np,surpyval as sp;warnings.simplefilter('ignore')
from scipy.optimize import minimize
from mpmath import mp,mpf
def L(q,v):   # (log b, log theta, a) for scaled v; the likelihood in v
    b,t=np.exp(q[0]),np.exp(q[1]);lA=q[2]+b*v-q[0]
    return np.sum(q[2]+b*v-(1+1/t)*np.logaddexp(0,np.log(t)+lA))
def best(v):
    o=None
    for lb in(-1,0,1,2):
        for lt in(-3,-1,0,1,2):
            r=minimize(lambda q:-L(q,v),[lb,lt,0.],method='Nelder-Mead',options=dict(maxiter=4000,xatol=1e-10,fatol=1e-13))
            if (o is None or r.fun<o.fun) and r.x[1]<8:o=r
    return -o.fun,o.x
def B(v):m=len(v);T=np.sum(v-v.min());return -m*np.log(T/m)-m
a,z=np.log([10,28,30,33.]),np.log([10,14,30,55.])
lo,hi=0.,1.
f=lambda w:best(a*(1-w)+z*w)[0]-B(a*(1-w)+z*w)
for _ in range(22):
    w=(lo+hi)/2
    if f(w)>2e-4:lo=w
    else:hi=w
v=a*(1-lo)+z*lo;v=v-v.max();top,q=best(v)
print('v',v,'best L - B',top-B(v),'at b, theta',np.exp(q[:2]))
from surpyval.recurrent import _frailty_proof as F
from surpyval.utils import frailty_proof as U
for c in(1,1e-3,1e-4,3e-5,1e-5,1e-6):
    x=1000*np.exp(c*v);vv=np.log(x/x.max())
    try:m=sp.recurrent.CrowAMSAA.fit(x,i=[1,2,3,4],frailty='gamma');said=('fitted',m.maximum,F.has_maximum(m)[0])
    except Exception as e:said=(type(e).__name__,str(e)[:90])
    # the same point, exact arithmetic with 50 digits, on the ages as given
    mp.dps=50;xs=[mpf(float(t)) for t in x];M=max(xs);V=[mp.log(t/M) for t in xs]
    b=mpf(float(np.exp(q[0])))/c;th=max(mpf(float(np.exp(q[1]))),mpf(10)**-12);al=mpf(float(q[2]))-mp.log(c)
    l=sum(al+b*t-(1+1/th)*mp.log(1+th*mp.exp(al+b*t)/b) for t in V);T=sum(t-min(V) for t in V);Bx=-4*mp.log(T/4)-4
    print('drawn together by',c,'| a point above B by',mp.nstr(l-Bx,6),'|',said)
    from scipy.optimize import linprog
    h=type('h',(),{})()
    d=1e-9*4/float(T)
    print('    the allowance raises B by',4*np.log(1/(1-d)) if d<1 else 'inf')
