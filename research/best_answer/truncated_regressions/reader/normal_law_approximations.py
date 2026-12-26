"""The means and the hazard of the normal law: an approximation's own error."""
import numpy as np, mpmath as mp
import surpyval.utils.covering_laws as cl
np.seterr(all="ignore"); mp.mp.dps=60
for z in (19.9,20.0001,21,25,40,100):
    h,H,d=cl._normal_hazard(np.array([float(z)])); Z=mp.mpf(float(z))
    ht=mp.exp(-Z*Z/2)/mp.sqrt(2*mp.pi)/(mp.erfc(Z/mp.sqrt(2))/2); dt=ht*(ht-Z)
    print(z,"h-true",float(h[0]-ht),"h'-true",float(d[0]-dt))
rng=np.random.default_rng(5); W=[0,0,0]
for _ in range(150):
    A,B=np.sort(rng.random(2)); k=rng.integers(4)
    if k==1:A=-np.inf
    if k==2:B=np.inf
    if k==3:A,B=-np.inf,np.inf
    q=10**rng.uniform(-3,4); u=rng.normal()*10**rng.uniform(-1,3)
    if k==2: pass
    L,m1,m2=(float(x[0]) for x in cl.Natural._means(*(np.array([x]) for x in (A,B,u,q))))
    Q,U=mp.mpf(q),mp.mpf(u); r=mp.sqrt(Q)
    z=lambda v:(U+Q*mp.mpf(v))/r
    a=z(A) if A>-np.inf else -mp.inf; c=z(B) if B<np.inf else mp.inf
    mp.mp.dps=60+int(min(3000,float(max(abs(a) if a!=-mp.inf else 0,abs(c) if c!=mp.inf else 0))**2/2*.44))
    if mp.mp.dps>2500: mp.mp.dps=60; continue
    Qf=lambda x: mp.erfc(x/mp.sqrt(2))/2
    P=(Qf(a) if a!=-mp.inf else 1)-(Qf(c) if c!=mp.inf else 0)
    ph=lambda x: mp.mpf(0) if abs(x)==mp.inf else mp.exp(-x*x/2)/mp.sqrt(2*mp.pi)
    ez=(ph(a)-ph(c))/P
    ez2=1+((a*ph(a) if abs(a)!=mp.inf else 0)-(c*ph(c) if abs(c)!=mp.inf else 0))/P
    lt=mp.log(P)+mp.log(2*mp.pi/Q)/2+U*U/(2*Q)
    e1=(ez*r-U)/Q; e2=(ez2*Q-2*U*ez*r+U*U)/Q**2/2
    size=1+abs(u)+q+abs(L)
    er=[abs(float(L-lt))/size,abs(float(m1-e1))/(1+abs(float(e1))),abs(float(m2-e2))/(1+abs(float(e2)))]
    W=[max(x,y) for x,y in zip(W,er)]; mp.mp.dps=60
print("log, mean v, mean v^2/2: worst relative error",W,"_LOST",cl._LOST)
