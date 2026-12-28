# one-sample Gompertz, inspected once / ranges / mixtures / late; seeds 0.. fixed first
import warnings
import numpy as np, surpyval as sp, sys, pickle, time
o={}; p=int(sys.argv[1])
for s in range(p*1000,p*1000+250):
    r=np.random.default_rng([97,s]); n=int(r.choice([6,12,30,150])); k=10**r.uniform(-2,4); b=r.choice([.4,.8,1.5]); life=k*r.weibull(b,n)+1e-3*k; imm=r.random(n)<(r.uniform(0,.6) if s%2 else 0); look=k*10**r.uniform(-1.5,1.5,n); m=s%5; d={}
    if m<3: x=look; c=np.where((life<look)&~imm,-1,1)
    if m==3: x=np.where(imm,look,life); c=imm.astype(int)
    if m==4: x=np.c_[np.where(imm,look,.8*life),np.where(imm,look,1.3*life)]; c=np.where(imm,1,2)
    if s%7==0: d["fixed"]={"shape":-1/k} if s%14 else {"rate":1/k}
    if s%11==0: d["n"]=r.integers(1,4,n)
    t=time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: q=sp.Gompertz.fit(x,c=c,**d); v=(float(q.neg_ll()),str(q.maximum),np.asarray(q.params).tolist(),[str(z.message)[:120] for z in w])
        except Exception as e: v=repr(e)[:120]
    o[s,m]=(v,time.time()-t)
pickle.dump(o,open(sys.argv[2],"wb"))
