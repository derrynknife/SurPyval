import numpy as np,surpyval as sp,warnings; warnings.simplefilter("ignore"); print(sp.__file__[:22]); cnt={}; shown=0; from surpyval.univariate.nonparametric._weighted import WeightedLadder
F=dict(KM=sp.KaplanMeier,NA=sp.NelsonAalen,FH=sp.FlemingHarrington)
for j in range(500):
    r=np.random.default_rng([281228,44,j]); n=int(r.integers(1,25)); x=r.exponential(1,n); x=np.ceil(4*x) if j%2 else x; c=(r.uniform(size=n)<.25)*1; c[0]=0; w=[np.exp(r.normal(0,1,n)),r.choice([1.,100.],n),r.choice([1.,1e-9],n)][j%3]; tl=np.where(r.uniform(size=n)<.6,x*r.uniform(.5,1,n)*.999,0) if j%4<2 else np.zeros(n); m=r.integers(1,4,n); ages=np.unique(x)
    for k,f in F.items():
        q=[np.nan_to_num(np.asarray(f.fit(x,c=c,n=m,tl=tl,w=w*s).cb(ages)),nan=-7) for s in(1.,.01,100.)]; u=max(np.max(abs(q[0]-b)) for b in q[1:]); cnt.setdefault((j%3,k),[0,0]); cnt[j%3,k][0]+=u>1e-7; cnt[j%3,k][1]=max(cnt[j%3,k][1],u)
        if u>1e-7 and shown<3:
            shown+=1; print(j,k,u,"x",x.tolist(),"c",c.tolist(),"w",w.tolist(),"n",m.tolist(),"tl",np.round(tl,3).tolist()); 
            for s in(1.,.01,100.): L=WeightedLadder(x,c,m,np.c_[tl,np.full(n,np.inf)],w*s); i=int(np.argmax(np.max(abs(q[0]-q[1]),axis=1)+np.max(abs(q[0]-q[2]),axis=1))); print("   scale",s,"time",i,"r",L.r[i:i+2]/s,"d",L.d[i:i+2]/s,"aside",np.flatnonzero(L.aside).tolist())
print(cnt)
