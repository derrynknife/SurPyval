import sys,json,warnings,numpy as np,surpyval as sp,time
O=[]; T=sp.RateTable([.002,.004,.01,.02,.04,.09],ages=[0,40,50,60,70,80])
def go(k,s,*a,**q):
    t=time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=sp.ExcessHazard.fit(*a,rate_table=q.pop("T",T),**q); O.append([k,s,m.maximum,float(m.neg_ll()),np.ravel(m.params).tolist(),sorted(str(z.message)[:110] for z in w),time.time()-t])
        except Exception as e: O.append([k,s,type(e).__name__,None,str(e)[:200],[],0])
for s in range(int(sys.argv[1])):
    r=np.random.default_rng([91,s]); n=int(r.integers(12,80)); Z=r.normal(size=(n,1)) if s%2 else r.integers(0,2,(n,1))*1.; h=.08*np.exp(.7*Z[:,0]); x=np.round(r.exponential(1/(h+.01)),2)+.01; c=(x>10).astype(int); x=np.minimum(x,10.); a=r.integers(40,85,n)*1.
    b=[None,2,4][s%3]; go("ordinary",s,x,Z,c=c,age=a,breaks=b); go("two covariates",s,x,np.c_[Z,r.normal(size=n)],c=c,age=a,breaks=b)
    go("all alike",s,x,np.ones((n,1)),c=c,age=a,breaks=b); d=np.ones(n,int); d[0]=0; go("one event",s,x,Z,c=d,age=a); go("no events",s,x,Z,c=np.ones(n,int),age=a)
    go("no excess",s,x,Z,c=c,age=a,breaks=b,T=sp.RateTable([.5,.6],ages=[0,60])); go("counts",s,x,Z,c=c,age=a,n=r.integers(1,5,n),breaks=b); go("separated",s,x,(c==0)[:,None]*1.,c=c,age=a)
json.dump(O,open(sys.argv[2],"w"))
