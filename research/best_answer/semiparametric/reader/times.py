import sys,time,warnings,numpy as np,surpyval as sp
warnings.simplefilter("ignore"); rng=np.random.default_rng(1); T0=time.time()
for N in (100,400,1000):
    Z=rng.normal(size=(N,3)); t=rng.weibull(1.5,N)*np.exp(-Z[:,0]*.4)*10; y=rng.uniform(.3,12,N); L=np.maximum(0,t-rng.uniform(0,2,N)); R=t+rng.uniform(0,2,N); tl=np.where(rng.random(N)<.5,L*rng.random(N),0); c=(t>14).astype(int)
    for nm,f in (("interval",lambda:sp.IntervalCoxPH.fit(np.column_stack([L,R]),Z,c=np.full(N,2))),("current status",lambda:sp.IntervalCoxPH.fit(y,Z,c=np.where(t<=y,-1,1))),("interval late",lambda:sp.IntervalCoxPH.fit(np.column_stack([L,R]),Z,c=np.full(N,2),tl=tl)),("odds",lambda:sp.ProportionalOdds.fit(np.minimum(t,14),Z,c=c)),
        ("2 causes",lambda:sp.CoxPH.fit(np.column_stack([L,R]),Z,c=np.full(N,2),e=np.array(["a","b"],dtype=object)[rng.integers(0,2,N)]))):
        if nm in("interval late","2 causes") and N>400: continue
        a=time.perf_counter(); m=f(); print(sys.argv[1],N,nm,"%.2f s"%(time.perf_counter()-a),m.maximum,getattr(m,"maximum_gap",None),flush=True)
        if time.time()-T0>85: sys.exit()
