"""tail.py's data, this checkout alone, a JSON line each.  python tail2.py FIRST LAST"""
from tail import *
for seed in range(int(sys.argv[1]),int(sys.argv[2])):
    r=np.random.default_rng([seed,120]); n=int(r.choice([20,60,200])); D=("Exponential","Weibull","LogNormal")[seed%3]; h=10.**-r.uniform(1,5)
    z=np.round(r.normal(size=n),2); Z=np.c_[z,z+h*r.normal(size=n)]; x=np.round(10*r.weibull(1.5,n)*np.exp(-.4*z),2)+.1; c=(r.random(n)<.2)*1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try: g=sp.PH(getattr(sp,D)).fit(x,Z=Z,c=c)
        except Exception as e: continue
    lim=10.**r.integers(2,5)*max(1,3*np.max(np.abs(g.params[g.k_dist:]))); t=time.time(); a=fit(getattr(sp,D),lim,x,Z,c)
    print(json.dumps([seed,D,n,h,g.maximum,float(g.neg_ll()),g.params[g.k_dist:].tolist(),a[0],a[1],None if a[2] is None else list(map(float,a[2])),a[3],round(time.time()-t,2)]),flush=True)
