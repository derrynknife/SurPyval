import tracemalloc,numpy as np,surpyval as sp,warnings,copy,pickle,threading; warnings.simplefilter("ignore")
from surpyval.univariate import discrete_time_regression as D
for n,q,b in((2000,1,"constant"),(2000,8,"constant"),(2000,1,"free"),(5000,3,"free")):
    r=np.random.default_rng(1); m=sp.DiscreteTimeRegression.fit(r.integers(1,20,n),np.round(r.normal(size=(n,q)),3),(r.random(n)<.3).astype(int),baseline=b)
    tracemalloc.start(); s0=tracemalloc.get_traced_memory()[0]; m.param_cb(m.parameter_names[0],method="bootstrap",n_boot=20,random_state=1); s1=tracemalloc.get_traced_memory()[0]; tracemalloc.stop()
    print(n,q,b,"counted %.2f MB a refit, held %.2f MB"%(m._table_bytes()/1e6,(s1-s0)/20/1e6),"kept",len(m._boot_refits))
r=np.random.default_rng(2); m=sp.DiscreteTimeRegression.fit(r.integers(1,8,30),r.integers(0,2,30),(r.random(30)<.3).astype(int),baseline="constant"); a=dict(method="bootstrap",n_boot=15)
v=m.param_cb(m.parameter_names[-1],random_state=1,**a); w=m.cb([1,2],[1],random_state=1,**a); v0,w0=np.array(v),np.array(w); np.asarray(v)[...]=99; w[...]=99
print("caller writes on the answer:",np.array_equal(m.param_cb(m.parameter_names[-1],random_state=1,**a),v0),np.array_equal(m.cb([1,2],[1],random_state=1,**a),w0))
c=copy.copy(m); d=copy.deepcopy(m); print("copies hold refits:","_boot_refits" in c.__dict__,"_boot_refits" in d.__dict__,"pickle size",len(pickle.dumps(m)))
for s in(True,np.True_,np.int8(1),1.0): 
    k=len(m._boot_refits)
    try: x=m.param_cb(m.parameter_names[-1],random_state=s,**a); print(repr(s),"kept",len(m._boot_refits)-k,np.array_equal(x,v0))
    except Exception as e: print(repr(s),type(e).__name__,str(e)[:80])
E=[]
def go(t):
    for s in range(40):
        try: assert np.array_equal(m.param_cb(m.parameter_names[-1],random_state=int((s*t)%9),method="bootstrap",n_boot=3),R[(s*t)%9],equal_nan=True)
        except BaseException as e: E.append(repr(e)[:80])
f=pickle.loads(pickle.dumps(m)); R=[f.param_cb(m.parameter_names[-1],random_state=s,method="bootstrap",n_boot=3) for s in range(9)]
import sys; sys.setswitchinterval(1e-6); T=[threading.Thread(target=go,args=(t,)) for t in range(1,9)]; [t.start() for t in T]; [t.join() for t in T]; print("threads: errors",len(E),E[:3],"kept",len(m._boot_refits))
