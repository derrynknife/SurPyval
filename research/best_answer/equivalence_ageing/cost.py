import time, warnings, numpy as np, surpyval as sp
from surpyval.univariate import _equivalence_proof as e, service_ageing as sa
warnings.simplefilter("ignore")
T0=[0.]
def wrap(f):
    def g(*a,**k):
        t=time.perf_counter(); r=f(*a,**k); T0[0]+=time.perf_counter()-t; return r
    return g
e.judge=wrap(e.judge); e.refuse_one_age=wrap(e.refuse_one_age); sa._proof=wrap(sa._proof)
def go(label,f,*a,**k):
    f(*a,**k); best=None
    for _ in range(3):
        T0[0]=0; t=time.perf_counter(); m=f(*a,**k); t=time.perf_counter()-t
        if best is None or t<best[0]: best=(t,T0[0],m.maximum)
    print("%-42s fit %.3f proof %.3f = %2.0f%% of the rest  %s"%(label,best[0],best[1],100*best[1]/(best[0]-best[1]),best[2]))
rng=np.random.default_rng(4)
for n in (30,300,3000):
    r=rng.choice([.02,.1,.5],n); L=2000*rng.weibull(2.,n); h=L/(1+10*r); c=(rng.random(n)<.3)*1; z=np.tile([0,1],n//2)
    I=rng.uniform(300,3000,n)/(1+10*r); k=np.ceil(h/300); ci=np.where(h<=I,2,1); x=np.column_stack([np.where(ci==2,300*(k-1),I),np.where(ci==2,300*k,I)])
    T=20*rng.weibull(2.,n)+.2; sv=[[*np.arange(g,q,g)] for g,q in zip(rng.choice([2,5,9],n),T)]
    for name in ("Weibull","LogNormal","Exponential","Gamma"):
        E=sp.Equivalence(getattr(sp,name)).fit; A=sp.ServiceAgeing(getattr(sp,name)).fit
        go(f"{name} clocks {n} exact",E,h,r*h)
        if name!="Gamma" and n<3000:
            go(f"{name} clocks {n} right",E,h,r*h,c=c); go(f"{name} clocks {n} intervals",E,x,x*r[:,None],c=ci)
            go(f"{name} service {n} right",A,T,sv,c=c)
        go(f"{name} service {n} exact",A,T,sv)
