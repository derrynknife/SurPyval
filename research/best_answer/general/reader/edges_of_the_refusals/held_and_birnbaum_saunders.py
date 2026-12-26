import warnings,surpyval as sp;warnings.simplefilter('ignore')
from mpmath import mp,mpf;mp.dps=50
def fit(D,*a,**k):
    try:
        m=getattr(sp,D).fit(*a,**k);return f'fitted {m.maximum} exists={m.maximum_exists}'
    except Exception as e:return type(e).__name__+': '+str(e)[:110]
def crossing(s,lo,hi):
    a=s(lo)>0
    if (s(hi)>0)==a: return None
    while True:
        m=(lo+hi)/2
        if m in(lo,hi):break
        if (s(m)>0)==a:lo=m
        else:hi=m
    return (lo,hi) if a else (hi,lo)
# Normal, mu held, inspected
for d in(2**-38,0,-2**-38): print('Normal mu=1 held, sum of terms',4*0+2*d,'|',fit('Normal',[2,8+d,4,6],c=[-1,-1,1,1],fixed={'mu':1.}))
# InverseGaussian, lam held at 1: failures 1,2 and 5 running at T
P=lambda x,h:mp.erfc(h/mp.sqrt(2*x))/mp.erf(h/mp.sqrt(2*x))
g=lambda T:2-sum(n*P(mpf(T),mpf(1)) for n in(5,))
p=crossing(g,0.1,1e4);print('IG held root',p)
for T in(p[0]*(1-1e-9),p[0]*(1-5e-13),p[0],p[1]*(1+5e-13)): print('IG lam=1 held, 5 running at',repr(T),'slope',mp.nstr(g(T),4),'|',fit('InverseGaussian',[1.,2.,T],c=[0,0,1],n=[1,1,5],fixed={'lam':1.}))
# BirnbaumSaunders, edge F = Phi(-v/sqrt x)
phi=lambda z:mp.exp(-z*z/2)/mp.sqrt(2*mp.pi); Phi=lambda z:mp.erfc(-z/mp.sqrt(2))/2
def bs(T,xs=(1,2,3),n=5):
    T=mpf(T); xs=[mpf(x) for x in xs]
    r=lambda v:phi(v/mp.sqrt(T))/Phi(v/mp.sqrt(T))
    v=mp.findroot(lambda v:sum(1/v-v/x for x in xs)+n*r(v)/mp.sqrt(T),mpf(2))
    return sum(v+x/v for x in xs)-n*r(v)*mp.sqrt(T)
print([ (T,mp.nstr(bs(T),4)) for T in(3,10,30,100,300)])
p=crossing(bs,3.,1000.)
if p:
    sg=1 if p[0]<p[1] else -1
    for T in(p[0]*(1-sg*1e-9),p[0]*(1-sg*1e-12),p[0]*(1-sg*2e-13),p[1]*(1+sg*1e-12)): print('BS 5 running at',repr(T),'slope',mp.nstr(bs(T),4),'|',fit('BirnbaumSaunders',[1.,2.,3.,T],c=[0,0,0,1],n=[1,1,1,5]))
