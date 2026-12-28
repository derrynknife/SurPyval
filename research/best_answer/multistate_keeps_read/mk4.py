# bytes counted against pickle; refit copies; threads on the regression's bootstrap and on _near_zero/_ends; seeds first
import copy,pickle,threading,sys,warnings,numpy as np; warnings.simplefilter("ignore")
exec(open("../mk1.py").read().split("k,Z=spells(200,1)")[0])
from surpyval._bootstrap import array_bytes
for n in(50,200,1000):
    k,Z=spells(n,1); m=C.fit(Z=Z,**k); q=m.cb([2.,7.],[.5],"ill",method="bootstrap",n_boot=10,random_state=1)
    f=list(m._boot_refits.values())[0]; f0=f.fits[0]
    print(n,"array_bytes/refit",array_bytes(f.fits)/10,"pickle/refit",len(pickle.dumps(f.fits))/10,"left in caches",sum(bool(getattr(g,"_cache",0)) for g in f.fits),"same attrs",set(vars(f0))==set(vars(copy.copy(f0)))or(set(vars(f0))^set(vars(copy.copy(f0)))))
    q2=m.cb([2.,7.],[.5],"ill",method="bootstrap",n_boot=10,random_state=1); print(" again same",np.array_equal(q,q2,equal_nan=True))
k,Z=spells(60,2); ref=C.fit(Z=Z,**k); want={s:ref.cb([2.,7.],[.5],"ill",method="bootstrap",n_boot=4,random_state=s) for s in range(7)}
m=C.fit(Z=Z,**k); E=[]; bad=[]; sys.setswitchinterval(1e-6)
def go(t):
    for j in range(20):
        s=(3*j+t)%7
        try:
            if not np.array_equal(want[s],m.cb([2.,7.],[.5],"ill",method="bootstrap",n_boot=4,random_state=s),equal_nan=True): bad.append(s)
        except BaseException as e: E.append(repr(e)[:90])
T=[threading.Thread(target=go,args=(t,)) for t in range(8)]; [t.start() for t in T]; [t.join() for t in T]; print("Cox bootstrap threads: errors",len(E),set(E),"other values",len(bad),"kept",len(m._boot_refits))
from surpyval._bootstrap import keep_last
from surpyval.univariate.competing_risks.regression._discrete_time_engine import remembered
g=remembered(lambda b:None if b[0]==0 else b.sum()); print("remembered None:",g(np.zeros(2)),g(np.zeros(2)))
g=remembered(lambda b:b[0]*2.); E=[]; bad=[]
def go(t):
    r=np.random.default_rng(t)
    for j in range(20000):
        x=np.array([float(r.integers(5))])
        try:
            if g(x)!=2*x[0]: bad.append(x)
        except BaseException as e: E.append(repr(e)[:90])
T=[threading.Thread(target=go,args=(t,)) for t in range(8)]; [t.start() for t in T]; [t.join() for t in T]; print("remembered threads: errors",len(E),"wrong",len(bad))
