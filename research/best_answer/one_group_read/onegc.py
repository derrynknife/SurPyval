"""Truncated regressions, dev beside new. python oneg.py A|B SEED SETS OUT"""
import pickle,sys,time,warnings,numpy as np, surpyval as sp
part,seed,sets,out=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
rng=np.random.default_rng([seed,ord(part)]); inf=np.inf; res={}
NA=["WeibullPH","WeibullAFT"]
NB=["ExponentialPH","WeibullPH","WeibullAFT","AFT:LogLogistic","PO:LogLogistic","PO:Weibull","AFT:LogNormal","PH:Gompertz"]
for i in range(sets):
    n=int(rng.integers(5,14))
    if part=="C":
        n=int(rng.integers(5,9)); Z=rng.integers(-2,4,(n,1))*1.0
        if np.ptp(Z)==0: Z[0]+=1
    elif part=="A":
        z=rng.integers(0,2,n)*1.0
        if z.min()==z.max(): z[0]=1-z[0]
        Z=z[:,None]
    else: Z=rng.normal(size=(n,1 if i%3 else 2)).round(1)
    x=np.round(np.exp(rng.normal(1.2,rng.choice([.4,.9,1.8]),n)),2)+.01
    late=rng.choice([.02,.3,2.0]); share=rng.choice([1.,.7,.4])
    tr=np.where(rng.random(n)<share,np.round(x*(1+late*rng.random(n)),2)+.01,inf)
    tl=np.where(rng.random(n)<rng.choice([0,.5,.9]),np.round(x*rng.uniform(.1,.99,n),3),-inf)
    if part=="B" and i%2: tr[:]=inf; tl=np.where(np.isfinite(tl),tl,np.round(x*.6,3)) # late entry alone
    if part=="C":
        x=np.round(np.exp(rng.uniform(-5.5,3,n)),3)+.001; tr=np.where(rng.random(n)<.6,np.round(x+np.exp(rng.uniform(-3,2,n)),3)+.001,inf); tl[:]=-inf
    c=np.zeros(n,int); X=np.column_stack([x,x])
    for j in range(n):
        u=rng.random()
        if part=="C": break
        if u<.12: c[j]=1
        elif u<.2: c[j]=-1
        elif u<.3:
            b=min(x[j]*1.3,tr[j])
            if b>x[j]: c[j]=2; X[j,1]=b
    cnt=rng.choice([2,20],n) if part=="C" else (rng.integers(1,20,n) if i%4==0 else rng.integers(1,3,n))
    ce=bool(i%5==0)
    names=[["ExponentialPH","ExponentialPH","ExponentialPH","WeibullPH","AFT:LogLogistic","PO:LogLogistic"][i%6]] if part=="C" else NA if part=="A" else [NB[i%8],NB[(i+3)%8]]
    for nm in names:
        a,_,b=nm.partition(":"); f=getattr(sp,a)(getattr(sp,b)) if b else getattr(sp,a)
        t=time.time()
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter("always")
            try:
                m=f.fit(X,Z=Z,c=c,n=cnt,tl=tl,tr=tr,center=ce)
                r=dict(p=np.array(m.params,float),v=-float(m.neg_ll()),m=m.maximum,ex=getattr(m,"maximum_exists",None),o=[(np.array(q.params),q.below) for q in getattr(m,"other_peaks",[])])
            except Exception as e: r=dict(p=None,v=None,m=type(e).__name__,ex=None,o=[],e=str(e)[:200])
        r["w"]=[str(q.message) for q in W]; r["t"]=time.time()-t
        r["d"]=dict(X=X,Z=Z,c=c,n=cnt,tl=tl,tr=tr,center=ce); res[i,nm]=r
    if i%20==0: pickle.dump(res,open(out,"wb"))
pickle.dump(res,open(out,"wb"))
