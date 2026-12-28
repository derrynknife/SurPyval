import sys,time,warnings; sys.path.insert(0,"../wt"); from dd import *; warnings.simplefilter("ignore")
r=np.random.default_rng(3)
for u in (1.,1e6):
  for d in list(DS)[:4]+["Normal"]:
    x=np.repeat([1.,2,4,8,12],8); y=(60-3.5*x)*np.exp(.15*r.normal(size=40))*u; c=np.zeros(40,int); t=time.time(); m=DD.fit(x,y,30*u,distribution=DS[d]); t1=time.time()-t; t=time.time()
    try: B=m.quantile_cb(.5,n_boot=60,random_state=1); C=m.cb([6.,9],n_boot=60,random_state=1).ravel()
    except Exception as e: B=[type(e).__name__,str(e)[:80]];C=[0]
    print(u,d,"fit",round(t1,2),"boot 60",round(time.time()-t,1),m.maximum,round(float(m.neg_ll()),4),B,np.round(C,4),flush=True)
    if u==1.:
        b=DD.fit(x,y,30.,distribution=DS[d],transform="best"); print("   best",b.transform,{k:round(v,4) for k,v in b.transform_scores.items()})
n=20000; x=np.repeat([1.,2,4,8],n//4); y=(60-3*x)*r.weibull(12,n)*1.0
for d in list(DS)[:4]: t=time.time(); m=DD.fit(x,y,30.,distribution=DS[d]); print(n,d,round(time.time()-t,2),m.maximum)
