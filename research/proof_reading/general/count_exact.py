# peaks of random polynomials in one parameter against an exact count (Sturm, in fractions); two: separable, turned by integers
import numpy as np, sympy as sp, time
from surpyval.utils._peak_count import count_levels
from surpyval.utils.enclosures import *
rng=np.random.default_rng(20261226); x=sp.symbols('x'); bad=none=n=0; t0=time.time()
def lev(c,lo,hi):  # exact level points of poly with integer coeffs/8 in (lo,hi) : list of up
    f=sum(sp.Rational(int(k),8)*x**i for i,k in enumerate(c)); g=sp.Poly(sp.diff(f,x),x); 
    if sp.gcd(g,g.diff(x)).degree()>0: return None
    out=[]
    for r in g.real_roots(multiple=True):
        if lo<r<hi: out.append(0 if sp.diff(f,x,2).subs(x,r).evalf(40)<0 else 1)
    return sorted(out)
def poly(c,t):
    y=0.0*t
    for k in c[::-1]: y=y*t+k/8
    return y
while time.time()-t0<35:
    c=rng.integers(-24,25,6).astype(float); c=np.r_[c,-8.]
    e=lev(c,-2.03,2.07)
    if e is None: continue
    f=count_levels(lambda p:poly(c,p[0]),[-2.03],[2.07]); n+=1
    if not f.complete: none+=1
    elif sorted(p.up for p in f.points)!=e: bad+=1; print(c,e,f)
print("one parameter",n,"no count",none,"wrong",bad)
bad=none=n=0
while time.time()-t0<60:
    c=np.r_[rng.integers(-8,9,4),-8.];d=np.r_[rng.integers(-8,9,4),-8.]
    e1=lev(c,-9,9);e2=lev(d,-9,9)
    if e1 is None or e2 is None: continue
    f=count_levels(lambda p:poly(c,p[0]+0.5*p[1])+poly(d,p[1]),[-6.1,-4.3],[6.2,4.4],boxes=30000);n+=1
    if not f.complete: none+=1
    elif sorted(p.up for p in f.points)!=sorted(a+b for a in e1 for b in e2): bad+=1;print(c,d,e1,e2,f.peaks,len(f.points))
print("two",n,"no count",none,"wrong",bad)
