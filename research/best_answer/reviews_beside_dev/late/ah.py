"""AH, and the other fits with a Gompertz, on right windows: params and labels, one line each."""
import numpy as np,warnings,surpyval as sp,json,sys; warnings.simplefilter("ignore"); Gz=sp.Gompertz
for s in range(24):
    r=np.random.default_rng([9510,s]); n=[15,40][s%2]; X=[];T=[];ZZ=[]; a=[.1,.02,-.03][s%3]
    while len(X)<n:
        z=r.uniform(0,1,2); arg=1+a*r.exponential()/(.05+.03*z[0]); y=np.log(arg)/a if arg>0 else 1e9; t=r.uniform(8,50)
        if y<t: X.append(y);T.append(t);ZZ.append(z)
    x,t,Z=map(np.array,(X,T,ZZ))
    for k in (1.,1e-3,1e3):
        for nm,f in {"AH":lambda:sp.AH(Gz).fit(x*k,Z=Z,tr=t*k),"AH one":lambda:sp.AH(Gz).fit(x*k,Z=Z[:,:1],tr=t*k),"AH both":lambda:sp.AH(Gz).fit(x*k,Z=Z,tr=t*k,tl=x*k*.3),"PH lfp-free tl":lambda:sp.PH(Gz).fit(x*k,Z=Z,tr=t*k,tl=x*k*.3)}.items():
            try: m=f(); o=[float(m.neg_ll()),str(m.maximum),np.ravel(m.params).tolist()]
            except Exception as e: o=["REF",str(e)[:60]]
            print(json.dumps([s,k,nm,*o]))
