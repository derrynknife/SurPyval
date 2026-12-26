import warnings, numpy as np, mpmath as mp, surpyval as sp
from surpyval.univariate.parametric._maximum_exists import read_data
warnings.simplefilter("ignore"); mp.mp.dps=50
def said(d,x,c,n,**o):
    a=read_data(getattr(sp,d),sp.SurpyvalData(x,c,n),**o)
    return "refused" if a.refusal else "to beat" if a.limit else "a maximum"
def true(r,n,k,first=1):
    # n failed at `first`, k running at r: slope at the infinite-mean law
    r=mp.mpf(float(r)); x=mp.mpf(first)
    ph=lambda h: mp.exp(-h*h/2/r)/mp.sqrt(2*mp.pi)
    S=lambda h: mp.erf(h/mp.sqrt(2*r))
    h=mp.findroot(lambda h: n*(1/h-h/x)+k*2*ph(h)/mp.sqrt(r)/S(h),mp.mpf(1.3))
    return n-k*(1-S(h))/S(h)
for n,k in ((1,1),(1,2),(2,3),(3,5),(1,3)):
    try: r0=float(mp.findroot(lambda r: true(r,n,k),(2,6),solver="anderson",tol=1e-30))
    except Exception as e:
        lo,hi=mp.mpf(1.0001),mp.mpf(1000)
        for _ in range(120):
            m=(lo+hi)/2
            if true(m,n,k)>0: lo=m
            else: hi=m
        r0=float(lo)
    r=r0
    for _ in range(40): r=np.nextafter(r,0)
    got=[]
    for _ in range(80):
        got.append((float(true(r,n,k)),said("InverseGaussian",[1.,r],[0,1],[n,k]),r)); r=np.nextafter(r,1e9)
    from collections import Counter
    print(n,k,"edge at",r0,Counter((s,"max" if t>0 else "none") for t,s,_ in got))
    for t,s,r in got:
        if s=="refused" and t>0: print("   FALSE REFUSAL at",repr(float(r)),"slope %.2g"%t); break
