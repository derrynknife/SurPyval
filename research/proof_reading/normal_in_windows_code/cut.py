# (mpmath is needed)
import numpy as np, mpmath as mp
from surpyval.univariate.parametric.fitters import direct_windows as D
rng=np.random.default_rng(2495); worst={}
np.seterr(all="ignore")
def ref(a,b,at):
    mp.mp.dps=int(80+max(0,(min(abs(a),abs(b)) if a*b>0 else 0)**2/2/2.3)*1.1+40)
    A,B=mp.mpf(a),mp.mpf(b)
    if A>0: up=lambda z:mp.erfc(z/mp.sqrt(2))/2; P=up(A)-(up(B) if mp.isfinite(B) else 0)
    else: up=lambda z:mp.erfc(-z/mp.sqrt(2))/2; P=(up(B) if mp.isfinite(B) else 1)-(up(A) if mp.isfinite(A) else 0)
    f=lambda z: mp.exp(-z*z/2)/mp.sqrt(2*mp.pi)/P if mp.isfinite(z) else mp.mpf(0)
    pa,pb=f(A),f(B); A=A if mp.isfinite(A) else mp.mpf(0); B=B if mp.isfinite(B) else mp.mpf(0)
    m1=pa-pb;m2=1+A*pa-B*pb;m3=2*m1+A**2*pa-B**2*pb;m4=3*m2+A**3*pa-B**3*pb
    c=mp.mpf(at); t1=m1-c; t2=m2-2*c*m1+c*c
    v=m2-m1**2; w=(m3-m1*m2)-2*c*v; q=(m4-m2**2)-4*c*(m3-m1*m2)+4*c*c*v
    return [mp.log(P)+c*c/2+mp.log(mp.sqrt(2*mp.pi)),t1,t2,v,w,q]
def err(tag,a,long):
    b=a+long; cut=D._cut(np.array([a]),np.array([b]),np.array([b-a if np.isfinite(b) else np.inf])); r=ref(a,b,float(cut.at[0]))
    g=[float(z[0]) for z in (cut.log_size,cut.mean,cut.mean_2,cut.v,cut.w,cut.q)]
    sc=[max(1,abs(r[0])),mp.sqrt(r[2]),r[2],r[3],mp.sqrt(r[3]*r[5]),r[5]]
    e=[float(abs((mp.mpf(x)-y)/s)) for x,y,s in zip(g,r,sc)]
    # what is left of the second slopes: the determinant
    det=float(abs((mp.mpf(g[3])*g[5]-mp.mpf(g[4])**2)/(r[3]*r[5]-r[4]**2)-1)); e.append(det)
    worst[tag]=[max(p,q) for p,q in zip(worst.get(tag,[0]*7),e)]
for _ in range(400):
    err("middle, just over 4",-float(rng.uniform(0,2)),float(rng.uniform(4,4.2)))
    err("middle, wide",-float(rng.uniform(0,6)),float(rng.uniform(4,40)))
    err("middle, open",-float(10**rng.uniform(-6,1.5)),np.inf)
    err("under 4, across",-float(rng.uniform(0,2)),float(rng.uniform(.5,3.99)))
    err("tail",float(rng.uniform(0,12)),float(10**rng.uniform(-2,2)))
    err("tail, open",float(10**rng.uniform(-3,1.9)),np.inf)
    err("left tail",-float(rng.uniform(5,40)),float(rng.uniform(.01,4)))
print("log size, mean, mean2, v, w, q, det"); [print(k,["%.0e"%x for x in v]) for k,v in worst.items()]
