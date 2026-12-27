"""Separated data and near misses: one failure (weights to 1e8) in the group.  A
JSON line each.  python sep.py FIRST LAST"""
from tail import *
for seed in range(int(sys.argv[1]),int(sys.argv[2])):
    r=np.random.default_rng([seed,121]); n=int(r.choice([8,20,60])); D=("Exponential","Weibull","LogNormal")[int(r.integers(3))]; kind=("separated","one failure","by a mix")[seed%3]
    z=np.arange(n)%2*1.; x=np.round(10*r.weibull(1.5,n),2)+.1; c=(r.random(n)<.2)*1; c[1:4:2]=0; w=np.round(10**r.uniform(0,r.choice([.1,4,8]),n)).astype(np.int64); Z=z[:,None]
    if kind!="one failure": c[z==0]=1
    else: c[z==0]=1; c[0]=0; w[0]=1
    if kind=="by a mix": e=np.round(r.normal(size=n),1); Z=np.c_[e,z-e]
    elif r.random()<.5: Z=np.c_[z,np.round(r.normal(size=n),1)]
    lim=float(r.choice([20,30,50,100,300,1e4])); size=10.**r.integers(-2,3); t=time.time(); a=fit(getattr(sp,D),lim/size,x,Z*size,c,w)
    print(json.dumps([seed,kind,D,n,int(w.max()),lim,a[0],a[1],None if a[2] is None else [float(v*size) for v in a[2]],a[3],round(time.time()-t,1)]),flush=True)
