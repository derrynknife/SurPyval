"""Coverage of the 95% bounds, on seeds of my own: cover.py PART."""
import sys,numpy as np,surpyval as sp,warnings; warnings.simplefilter("ignore"); print(sp.__file__[:22],flush=True)
def one(n,kind,r):
    w=np.exp(r.normal(0,.7,n)) if kind=="logn" else np.where(r.uniform(size=n)<.2,10.,1.) if kind=="1,10" else np.where(r.uniform(size=n)<.5,3.,1.) if kind=="telling" else np.ones(n)
    # telling: hazards 1.6 (weight 3) and .4: the truth is the weighted population curve
    h=np.where(w==3,1.6,.4) if kind=="telling" else np.ones(n); y=r.exponential(1/h); z=r.exponential(4,n); return np.minimum(y,z),(z<y)*1,w
def truth(kind,t): return np.exp(-t) if kind!="telling" else (3*np.exp(-1.6*t)+np.exp(-.4*t))/4
for n,kind in((20,"1,10"),(50,"1,10"),(50,"logn"),(200,"1,10"),(50,"telling"),(50,"same")):
    for nm in("KaplanMeier","NelsonAalen","FlemingHarrington"):
        H={}; r=np.random.default_rng([281228,41,n,len(kind)]); fx=[0,0]
        for _ in range(600):
            x,c,w=one(n,kind,r); o=np.argsort(x); X,C,W=x[o],c[o],w[o]; R=np.cumsum(W[::-1])[::-1]; f=np.flatnonzero(C==0); a=[i for i in f if W[i]/R[i]>.5]
            at={"median":f[len(f)//2],"last but one":f[-2],"last":f[-1]}; 
            if a: at["first aside"]=a[0]
            M=getattr(sp,nm).fit(x,c=c,w=w); k=list(at); B=np.asarray(M.cb(X[[at[q] for q in k]],on="sf"))
            for q,(l,u) in zip(k,B):
                s=truth(kind,X[at[q]]); H.setdefault(q,[0,0,0]); H[q][0]+=l<=s<=u; H[q][1]+=1; H[q][2]+=np.isnan(l+u)
            for tt,key in((1.,"age 1"),(2.,"age 2")):
                if X[-1]>tt: l,u=np.ravel(M.cb([tt],on="sf")); H.setdefault(key,[0,0,0]); H[key][0]+=l<=truth(kind,tt)<=u; H[key][1]+=1; H[key][2]+=np.isnan(l+u)
        print(n,kind,nm,{q:(round(v[0]/v[1],3),v[1],v[2]) for q,v in H.items()},flush=True)
