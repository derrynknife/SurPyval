# Offsets: 1. y, y', y'' of each chart over a cell against 50 digits inside it; 2. each row's term, slope and bend over a range of z
import numpy as np,mpmath as mp,time,sys
from surpyval.univariate.parametric.fitters import offset_cells as C
from surpyval.utils.enclosures import Iv
mp.mp.dps=50; np.seterr(all='ignore'); T0=time.time(); rng=np.random.default_rng(1201); res={}
def note(k,x,lo,hi,info):
    r=res.setdefault(k,[0,0,0.,None]); r[0]+=1; out=float(max(mp.mpf(float(lo))-x if np.isfinite(lo) else -1,x-mp.mpf(float(hi)) if np.isfinite(hi) else -1))
    if out>0: r[1]+=1
    if out>r[2]: r[2:]=[out,info]
F={'far':lambda d:(lambda s:mp.log(1+s*d)/s if s else d),'near':lambda d:(lambda q:mp.log(d+mp.exp(-q))),'corner':lambda d:(lambda e:e*mp.log(d+mp.exp(-1/e)) if e else mp.mpf(0))}
while time.time()-T0<30:
    nm=['far','near','corner'][int(rng.integers(3))]; ch=dict(far=C._Far,near=C._Near,corner=C._Corner)[nm]
    if nm=='far': lo=rng.choice([0,rng.random()]); hi=min(1,lo+10.**rng.uniform(-4,-.9)); d=rng.choice([rng.random(),10.**rng.uniform(-8,0),-10.**rng.uniform(-4,1)])
    elif nm=='near': lo=rng.uniform(0,20)*rng.choice([0,1]); hi=lo+10.**rng.uniform(-3,0); d=rng.choice([rng.random(),10.**rng.uniform(-10,0),-10.**rng.uniform(-6,0)])
    else: lo=0.; hi=1/rng.uniform(7,30); v=np.exp(-1/hi); d=float(rng.choice([max(rng.random(),1.01e3*v),1-10.**rng.uniform(-8,-2),1.])); 
    if nm=='corner' and v>.999e-3*d: continue
    D=Iv(np.array([d])); a=ch.reached(D,np.array([lo]),np.array([hi]))[0]
    if not a[0,0]: continue
    A=ch.ages(D,np.array([lo]),np.array([hi])); f=F[nm](mp.mpf(d))
    for u in (rng.random(),.5,1e-3,.8):
        s=mp.mpf(lo)+mp.mpf(u)*(mp.mpf(hi)-mp.mpf(lo)); 
        if nm=='far': w=1+s*d; y=f(s); y1=(d/w-y)/s; y2=(-(mp.mpf(d)/w)**2-2*y1)/s
        elif nm=='near': v_=mp.exp(-s); w=d+v_; y=mp.log(w); y1=-v_/w; y2=v_*d/w**2
        else: v_=mp.exp(-1/s); w=d+v_; y=s*mp.log(w); y1=mp.log(w)+v_/(s*w); y2=v_/(s**3*w)*(1-v_/w)
        for q,x,I in zip(('y',"y'","y''"),(y,y1,y2),A): note((nm,q),x,np.broadcast_to(I.lo,(1,1))[0,0],np.broadcast_to(I.hi,(1,1))[0,0],(d,lo,hi,float(s)))
S=lambda z:mp.erfc(z/mp.sqrt(2))/2
T={'smallest':{0:lambda z:z-mp.exp(z),1:lambda z:-mp.exp(z),-1:lambda z:mp.log(-mp.expm1(-mp.exp(z)))},'logistic':{0:lambda z:-z-2*mp.log1p(mp.exp(-z)),1:lambda z:-mp.log1p(mp.exp(z)),-1:lambda z:-mp.log1p(mp.exp(-z))},'normal':{0:lambda z:-z*z/2-mp.log(2*mp.pi)/2,1:lambda z:mp.log(S(z)),-1:lambda z:mp.log(S(-z))}}
while time.time()-T0<55:
    law=['smallest','logistic','normal'][int(rng.integers(3))]; k=int(rng.integers(-1,2)); a=rng.normal(0,4)*rng.choice([1,1,3]); 
    if law=='smallest': a=min(a,3.)
    b=a+10.**rng.uniform(-6,.5); I=Iv(np.array([[a]]),np.array([[b]])); K=C._KINDS[law][k]; f=T[law][k]
    for u in (0.,.37,1.):
        z=mp.mpf(a)+mp.mpf(u)*(mp.mpf(b)-mp.mpf(a)); h=mp.mpf(10)**-12
        mp.mp.dps=70; g=[f(z-h),f(z),f(z+h)]; mp.mp.dps=50
        for q,x,fn,tol in (('value',g[1],K.value,0),('slope',(g[2]-g[0])/(2*h),K.first,1e-20),('bend',-(g[2]+g[0]-2*g[1])/h**2,K.bend,1e-20)):
            R=fn(I); lo,hi=(float(np.broadcast_to(v,(1,1))[0,0]) for v in (R.lo,R.hi)); note((law,k,q),x,lo-tol*(1+abs(lo)),hi+tol*(1+abs(hi)),(a,b,u))
for k in res: print(k,'tried %d outside %d by up to %.2e %s'%tuple(res[k]))
