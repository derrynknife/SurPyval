import sys; from note1 import *
for s in (60,176,173,120,40):
    r=np.random.default_rng(51000+s); m=int(r.integers(8,40)); T=np.c_[r.weibull(r.choice([.15,.3,.5]),m)*r.choice([1.,10,100]),r.weibull(r.choice([.8,1.5,3]),m)*r.choice([1.,3.,10.])]
    t=T.min(1); e=np.array(["a","b"],object)[T.argmin(1)]; X=np.c_[np.floor(t),np.floor(t)+1]; c=np.full(m,2); z=X[:,0]>=6; X[z]=6; c[z]=1; e[z]=None
    try: M=fit(X,e,c); print(s,getattr(M,"maximum",""),M.neg_ll(),true(X,e,c,M),[M.models[k].params.round(5).tolist() for k in "ab"],sorted((int(a),k,int(q)) for (a,_),k,q in zip(X,map(str,e),c)),flush=True)
    except Exception as q: print(s,repr(q)[:90])
