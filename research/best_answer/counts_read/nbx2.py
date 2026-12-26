import time,warnings,collections,numpy as np,surpyval as sp
from surpyval.univariate.parametric import _negative_binomial_windows as W
warnings.simplefilter('ignore'); np.seterr(all='ignore'); C=collections.Counter(); T=time.time(); s=0; hit=[]; fits=0; edgy=[]
while time.time()-T<60:
    rng=np.random.default_rng([31313,s]); s+=1; k=int(rng.integers(1,4)); e=int(rng.integers(1,6))
    xf=e+1+rng.integers(0,6,k); xr=e+rng.integers(1,12,2); x=np.r_[xf,xr].astype(float); c=np.r_[np.zeros(k,int),1,1]; n=np.r_[rng.integers(1,4,k),rng.integers(1,int(rng.choice([4,12,60])),2)]; tl=np.full(k+2,float(e)); 
    if rng.random()<.5: tl=np.maximum(1,np.minimum(tl+rng.integers(-2,3,k+2),np.where(c==0,x-1,x)))
    tl=np.minimum(tl,x-1)
    d=sp.SurpyvalData(x,c,n,tl=tl); R=W.windowed(d)
    if R is None: continue
    B=max(q.log_likelihood for q in W.edges(R)); at=-np.exp(np.linspace(-36,4,4000)); L=R.at(np.full(4000,-200.),at)[0]; true=max(B,np.nanmax(L)); C['tried']+=1
    if true<=B+1e-7: continue
    C['edge short']+=1
    ug,vg=np.meshgrid(np.r_[-200.,np.linspace(-40,3,60)],-np.exp(np.linspace(-34,2,90))); Z=R.at(ug.ravel(),vg.ravel())[0].reshape(ug.shape); inner=np.nanmax(Z[:,1:]); 
    if inner>true+1e-6: C['a member above']+=1; continue
    C['best on the edge']+=1; edgy.append((s-1,true-B))
    if fits>=7: continue
    fits+=1
    try: m=sp.NegativeBinomial.fit(d)
    except Exception as q: C['refused']+=1; continue
    ll=-m.neg_ll(); key=(m.maximum,m.maximum_exists,'below the true edge' if ll<true-1e-7 else 'above'); C[key]+=1
    if m.maximum_exists: hit.append((true-ll,s-1,x.tolist(),c.tolist(),n.tolist(),tl.tolist(),m.params.tolist(),ll,'edges said',B,'really',true,'at log q',at[int(np.nanargmax(L))],m.maximum))
print(s,dict(C)); [print('  ',h) for h in sorted(hit,reverse=True)[:3]]
if False:
    import mpmath as mp; mp.mp.dps=60; h=min(hit,key=lambda q:len(q[2])*100+sum(q[4])); lq=mp.mpf(h[13-0]) if False else None
    x,c,n,tl=h[2:6]; v=mp.mpf(float(h[12])); p=-mp.expm1(v); q=mp.exp(v)
    F=lambda y:sum(q**j/mp.mpf(j) for j in range(1,int(y)))         # sum below y
    whole=-mp.log(p); S=lambda y:whole-F(y); t=0
    for a,b,w,e in zip(x,c,n,tl): t+=int(w)*mp.log((S(a) if b else q**int(a-1)/mp.mpf(int(a-1)))/S(e))
    print('smallest:',h); print('log-series law there in 60 digits:',mp.nstr(t,12))
