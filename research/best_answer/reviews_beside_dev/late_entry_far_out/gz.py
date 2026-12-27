import surpyval as sp,numpy as np,warnings,json,sys
out=[]
for i in range(int(sys.argv[2])):
    r=np.random.default_rng([271226,55,i]); m=int(r.choice([2,3,4,5,8,15])); x=np.round(r.choice([.5,1.5,3.])*0+r.weibull(r.choice([.6,1.5,3]),m)*10+.1,2); k=r.choice([0,1,-1,2],m,p=[.4,.2,.2,.2]); X=np.where((k==2)[:,None],np.c_[x,np.round(x*1.5+.1,2)],np.c_[x,x])
    n=r.integers(1,6,m); tl=np.where(r.uniform(size=m)<.6,np.round(x*r.uniform(.1,.99,m),2),0); tr=np.where((r.uniform(size=m)<.6)&(k!=1),np.round(X[:,1]*r.uniform(1.05,4,m),2),np.inf)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: q=sp.Gompertz.fit(X if (k==2).any() else x,c=k,n=n,tl=tl,tr=tr); o=[q.maximum,float(q.log_likelihood),[float(v) for v in q.params]]
        except Exception as e: o=[type(e).__name__,None,str(e)[:80]]
    out.append(o+[[str(v.message)[:70] for v in w]])
json.dump(out,open(sys.argv[1],"w"))
