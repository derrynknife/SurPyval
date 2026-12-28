import threading,sys,warnings,numpy as np,surpyval as sp,pickle; warnings.simplefilter("ignore")
r=np.random.default_rng(2); m=sp.DiscreteTimeRegression.fit(r.integers(1,8,30),r.integers(0,2,30),(r.random(30)<.3).astype(int),baseline="constant"); E=[]
class F: pass
def go(t):
    for q in range(20000):
        k=(q*t)%13
        try:
            v=m._kept_refits(k,1,lambda:("of",k))
            if v!=("of",k): E.append("WRONG")
        except BaseException as e: E.append(repr(e)[:70])
sys.setswitchinterval(1e-6); T=[threading.Thread(target=go,args=(t,)) for t in range(1,9)]; [t.start() for t in T]; [t.join() for t in T]; print("errors",len(E),set(E),"kept",len(m._boot_refits))
m=pickle.loads(pickle.dumps(m)); a=dict(method="bootstrap",n_boot=5); R=[m.param_cb(m.parameter_names[-1],random_state=s,**a) for s in range(9)]; E=[]
def go(t):
    for q in range(40):
        s=(q*t)%9
        try:
            if not np.array_equal(m.param_cb(m.parameter_names[-1],random_state=s,**a),R[s],equal_nan=True): E.append("WRONG")
        except BaseException as e: E.append(repr(e)[:70])
T=[threading.Thread(target=go,args=(t,)) for t in range(1,9)]; [t.start() for t in T]; [t.join() for t in T]; print("bounds: errors",len(E),set(E),"kept",len(m._boot_refits))
