"""Can a real peak be called "no finite maximum"?  Covariates that nearly agree
(1e-5 to 1e-6), many units, an ordinary effect.  Only fits where the free fit is
verified."""
from tail import *
C=Counter()
for seed in range(int(sys.argv[1]),int(sys.argv[2])):
    r=np.random.default_rng([seed,122]); n=int(r.choice([200,1000])); h=10.**-r.uniform(4.5,6.3); D=("Exponential","Weibull")[seed%2]
    z=np.round(r.normal(size=n),1); Z=np.c_[z,z+h*r.normal(size=n)]; x=np.round(10*r.weibull(1.5,n)*np.exp(-.4*z),1)+.1; w=np.round(10**r.uniform(0,4,n)).astype(np.int64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try: g=sp.PH(getattr(sp,D)).fit(x,Z=Z,n=w)
        except Exception: C["refused"]+=1; continue
    a=fit(getattr(sp,D),100*max(1,3*np.max(np.abs(g.params[g.k_dist:]))),x,Z,np.zeros(n,int),w); C[(g.maximum,a[0])]+=1
    if a[0]=="no finite maximum" and g.maximum=="verified": print(seed,D,n,"%.1e"%h,g.neg_ll(),a[:3],a[3])
print(C)
