import numpy as np,surpyval as sp,warnings,time; warnings.simplefilter("ignore"); print(sp.__file__[:22])
for F in(2,5,20,100):
  for N in(10**3,10**4,10**5,10**6,10**7):
    o=[]; slow=0
    for j in range(12):
        r=np.random.default_rng([281228,8,F,N,j]); k=10**r.uniform(-.3,1.3); x=np.sort(r.gamma(k,1/k,F)); e=x.max()*r.uniform(.3,1.5,20); n=np.r_[np.ones(F,int),np.full(20,N//20)]
        t=time.time(); m=sp.Gamma.fit(np.r_[x,e],c=np.r_[np.zeros(F,int),np.ones(20,int)],n=n); slow=max(slow,time.time()-t); o.append((m.optimizer=="direct",m.maximum))
    print(F,N,"direct",sum(a for a,_ in o),"of 12;",{q:sum(b==q for _,b in o) for q in {b for _,b in o}},"slowest",round(slow,2),flush=True)
