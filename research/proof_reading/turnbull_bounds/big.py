import time,warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
for n,g in ((2000,None),(20000,None),(200000,40)):
    r=np.random.default_rng([5,n]); T=10*r.weibull(2,n); lo=T*r.uniform(.6,1,n); hi=T*r.uniform(1,1.4,n)
    if g: lo,hi=np.floor(T*2)/2,np.floor(T*2)/2+.5
    c=np.full(n,2); q=r.random(n)<.4; lo[q]=np.round(lo[q]*r.random(q.sum()),1); hi[q]=lo[q]; c[q]=1; e=r.random(n)<.1; 
    e&=~q; lo[e]=hi[e]=np.round(T[e],1); c[e]=0
    t=time.time(); M=sp.Turnbull.fit(np.column_stack([lo,hi]),c=c); t=time.time()-t; v=np.asarray(M.greenwood); i=np.diff(np.r_[0,v]); ok=np.isfinite(v)
    print(n,"pieces",len(M.x),"%.2f s"%t,"undefined",(~ok).sum(),"falls",(i[np.isfinite(i)]<0).sum(),"last",v[ok][-3:],"S",M.R[ok][-3:])
