import numpy as np,surpyval as sp,warnings,time,collections
T=time.time(); C=collections.Counter()
for s in range(100000):
    if time.time()-T>230: break
    r=np.random.default_rng([7171,s]); n=int(r.choice([6,9,14])); off=float(r.choice([0,.5,2,5])); x=np.round(r.weibull(1.5,n)*10+1,1); c=(r.random(n)<.2).astype(int); z=np.round(r.normal(size=n),1)+off if s%2 else r.integers(0,2,n)+off
    f=['LogLogistic','Logistic'][s%2 if s%4<2 else 1-s%2]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try: m=sp.PH(getattr(sp,f)).fit(x,z,c=c)
        except Exception as e: C[off,type(e).__name__]+=1; continue
    q=[str(v.message) for v in w if 'closes on' in str(v.message)]; bad=[v for v in w if 'did not reach' in str(v.message)]
    C[off,m.maximum,bool(q),bool(bad)]+=1
    if q: print(s,f,off,x.tolist(),z.tolist(),c.tolist(),q[0][:60],m.params)
for k,v in sorted(C.items(),key=str): print(k,v)
