"""Real fits: every walk done by dev's code and by the branch's, compared."""
import sys,time,warnings,signal,numpy as np,surpyval as sp; from collections import Counter
sys.path.insert(0,"../wt"); import bp_old as O, surpyval.univariate.regression._baseline_profile as N, surpyval.univariate.regression._fit_skeleton as F
warnings.simplefilter("ignore"); C=Counter(); new=N.walk_profile; bad=[]
class Late(Exception): pass
def both(fun,x,j,one=(),floor=1.):
    b=new(fun,x,j,one,floor); c=[0]; p=O.profile_point; t=time.time()
    def pp(*a):
        c[0]+=1
        if c[0]>400 or time.time()-t>20: raise Late
        return p(*a)
    O.profile_point=pp
    try: a=O.walk_profile(fun,x,j,one,floor)
    except Late: C["dev did not end; branch: "+str(b and b.kind)]+=1; return b
    finally: O.profile_point=p
    same=(a is None)==(b is None) and (a is None or (a.kind==b.kind and a.running==b.running and (a.res is None or np.array_equal(a.res.x,b.res.x))))
    C["same" if same else "DIFFERS"]+=1
    if not same: bad.append((seed,k,d,a,b))
    return b
F.walk_profile=both; t0=time.time()
for seed in range(100000):
    if time.time()-t0>float(sys.argv[1]): break
    r=np.random.default_rng([seed,110]); n=int(r.integers(5,40)); k=("PH","PO","AFT")[seed%3]; d=("LogNormal","Weibull","LogLogistic","Gamma","ExpoWeibull","Gompertz")[int(r.integers(0,6))]
    Z=(r.random(n)<.5)*1.; x=np.round(10**r.normal(0,r.choice([.2,2]),n),3)+.001; c=(r.random(n)<.4)*1
    if r.random()<.5: c[Z==1]=1
    if r.random()<.3: x=np.where(Z==1,x+3,x)
    if c.sum()>n-2: continue
    C["fits"]+=1
    try: getattr(sp,k)(getattr(sp,d)).fit(x=x,Z=Z[:,None],c=c)
    except Exception as e: C["refused"]+=1
print(dict(C),bad[:3])
