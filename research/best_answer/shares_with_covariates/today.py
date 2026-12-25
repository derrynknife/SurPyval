import sys, time, warnings, numpy as np, surpyval as sp
warnings.simplefilter("always")
F={'mix':sp.MixtureCure,'ptc':sp.PromotionTimeCure,'zi':sp.ZeroInflated}
def data(name):
    r=np.random.default_rng(7)
    n=60; z=np.repeat([0.,1.],n//2); w=10*r.weibull(1.5,n)*np.exp(-.4*z)
    cured=r.random(n)<np.where(z>0,.5,.25)
    if name=='good': x=np.where(cured,60,np.minimum(w,60)); c=(cured|(w>60)).astype(int)
    if name=='short follow-up': x=np.minimum(w,5); c=(w>5).astype(int)
    if name=='group 1 none failed': x=np.where(cured,60,np.minimum(w,60)); c=(cured|(w>60)).astype(int); c[z>0]=1
    if name=='group 1 all failed': x=np.where(cured,60,np.minimum(w,60)); c=(cured|(w>60)).astype(int); x[z>0]=w[z>0]; c[z>0]=0
    if name=='all failed': x=w; c=np.zeros(n,int)
    if name=='one age per group': x=np.where(cured,60,np.where(z>0,5.,9.)); c=cured.astype(int)
    if name=='one age': x=np.where(cured,60,7.); c=cured.astype(int)
    return x,z,c
m=sys.argv[1]
for name in ['good','short follow-up','group 1 none failed','group 1 all failed','all failed','one age per group','one age']:
    for law in ('Weibull','LogNormal','Exponential','Gamma','LogLogistic'):
        x,z,c=data(name)
        if m=='zi':
            r=np.random.default_rng(3); x=np.where(r.random(x.size)<.2,0,x); c=np.where(x==0,0,c)
        t=time.perf_counter()
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter("always")
            try:
                f=F[m](getattr(sp,law)).fit(x,z,c=c); out=f"{f.maximum:18s} ll={-f._neg_ll:.6f}"
            except Exception as e: out='REFUSED '+type(e).__name__+': '+str(e)[:130]
        print(f"{m} {name:20s} {law:11s} {time.perf_counter()-t:5.2f}s {out}", '| W: '+str(W[0].message)[:110] if W else '',flush=True)
