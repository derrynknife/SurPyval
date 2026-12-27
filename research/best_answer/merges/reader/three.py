"""One sample in windows: what each tree says.  FIRST LAST OUT"""
import sys,json,time,warnings,signal,numpy as np,surpyval as sp
def _late(*a): raise TimeoutError("too long")
signal.signal(signal.SIGALRM,_late); np.seterr(all="ignore")
FAM=["Gompertz","Weibull","LogLogistic","LogNormal","Gumbel","GumbelLEV","Logistic","Normal","Gompertz","Gamma"]
def data(s):
    r=np.random.default_rng([s,2500]); n=int(r.choice([3,4,5,7,12,25],p=[.2,.25,.2,.15,.1,.1])); x=np.round(np.exp(r.normal(1.5,r.choice([.1,.5,1.2]),n)),2)+.01; W=s//10%4; tr=np.full(n,np.inf); tl=np.zeros(n); c=r.choice([0,1,-1],n,p=[(1,0,0),(.6,.4,0),(.4,.3,.3),(.1,.45,.45)][int(r.integers(4))])
    if W in(0,2): tl=np.where(r.random(n)<r.choice([.6,1]),np.round(x*r.uniform(.2,.98,n),2),0.)
    if W in(1,2): tr=np.where((r.random(n)<.7)&(c!=1),np.round(x*r.uniform(1.01,3,n),2)+.01,np.inf)
    if W==3 and r.random()<.7: tl=np.full(n,np.round(x.min()*.8,2))
    X=np.c_[x,x]
    if r.random()<.3: q=(c==0)&(r.random(n)<.6); X[q,0]=np.maximum(np.round(x[q]*r.uniform(.4,.95),2),tl[q]); c=np.where(q&(X[:,0]<X[:,1]),2,c)
    k=dict(c=c,n=r.integers(1,6,n)); k["x"]=X if (c==2).any() else x
    if (tl>0).any(): k["tl"]=tl
    if np.isfinite(tr).any(): k["tr"]=tr
    return k
if __name__=="__main__":
    out=open(sys.argv[3],"w")
    for s in range(int(sys.argv[1]),int(sys.argv[2])):
        name=FAM[s%10]; k=data(s); signal.alarm(60); t=time.time(); rec=dict(s=s,m=name)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                m=getattr(sp,name).fit(**k); rec.update(lab=m.maximum,ll=-float(m.neg_ll()),p=[float(v) for v in m.params],gap=m.maximum_gap,w=[str(q.message) for q in w])
                try: rec.update(ex=m.maximum_exists)
                except Exception as e: rec.update(ex=repr(e)[:60])
            except Exception as e: rec.update(lab=type(e).__name__,msg=str(e)[:260])
        signal.alarm(0); rec["t"]=round(time.time()-t,2); out.write(json.dumps(rec)+"\n"); out.flush()
