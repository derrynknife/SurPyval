from shift import *
import time
from surpyval.recurrent import *
out=print
XR=np.concatenate([np.sort(np.round(np.random.default_rng(k).random(7)**.8*60,1)).tolist()+[60.] for k in range(6)]); I=np.repeat(np.arange(6),8); CC=np.tile([0]*7+[1],6)
out("== unchanged subclasses, bit for bit")
for name in F:
    fam=getattr(sp,name); s=same(name); t0=time.perf_counter()
    for kw in (dict(x=X),dict(x=X,c=C),dict(x=X,c=C,tl=X*.3)):
        try: a=fam.fit(**kw)
        except Exception: continue
        b=s.fit(**kw)
        if a.params.tolist()!=b.params.tolist() or a.maximum!=b.maximum or a.optimizer!=b.optimizer: out(name,list(kw),a.params,b.params,a.maximum,b.maximum)
for P in (HPP,CrowAMSAA,Duane,CoxLewis):
    Q=type("Q",(type(P),),{"n":1})(); a,b=P.fit(XR,I,CC),Q.fit(XR,I,CC); out(type(P).__name__,a.params.tolist()==b.params.tolist(),a.maximum,b.maximum)

for n in ('Exponential','Normal','Weibull'):
  q=same(n); t=time.perf_counter(); [q.fit(X) for _ in range(40)]; out(n,'40 fits %.3f'%(time.perf_counter()-t))
