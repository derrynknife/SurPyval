"""Covariates.lean written out in Python beside WeibullPH; and the conditions of Existence.lean beside fit(). Seeds 91000 + s."""
import numpy as np,surpyval as sp,warnings; warnings.simplefilter("ignore")
exec(open("defs.py").read().split('print("log_likelihood_at')[0])
def phll(R,Z,a,b,g): return sum(w[5]*(np.log(seen(A,b,w))-np.log(between(A,b,w[3],w[4]))) for w,z in zip(R,Z) for A in [a*np.exp(-(g@z)/b)])
def pack(R): return dict(x=[[w[1],w[2]] if w[0]==2 else [w[1],w[1]] for w in R],c=[w[0] for w in R],n=[w[5] for w in R])
wst=0;k=0
for s in range(40):
    r=np.random.default_rng(91000+s); R=[]; 
    while len(R)<16:
        q=int(r.choice([0,0,1,-1,2])); u=float(r.integers(1,10)); w=(q,u,u+float(r.integers(1,4)),float(r.choice([0,0,1,2])),np.inf,int(r.integers(1,3)))
        if legal(w): R.append(w)
    Z=np.c_[np.arange(16)%2,r.normal(size=16).round(2)].astype(float)
    try: M=sp.WeibullPH.fit(**pack(R),Z=Z,tl=[w[3] for w in R])
    except Exception as e: continue
    p=np.asarray(M.params,float); names=list(getattr(M,"parameter_names",[])); v=phll(R,Z,p[0],p[1],p[2:]); wst=max(wst,abs(v+M.neg_ll())/(1+abs(v))); k+=1
print("WeibullPH",k,"fits, names",names,"worst",wst)
# existence without windows
C={}
for s in range(400):
    r=np.random.default_rng(92000+s); R=[]
    m=int(r.integers(1,5)); only=s%2
    while len(R)<m:
        q=int(r.choice([1,-1] if only else [0,1,-1,2])); u=float(r.integers(1,6)); w=(q,u,u+float(r.integers(1,3)),0.,np.inf,int(r.integers(1,4))); R.append(w)
    lo=max([w[1] for w in R if w[0] in(0,1,2)]+[0]); hi=min([w[1] if w[0]<1 else w[2] for w in R if w[0]!=1]+[np.inf]); ex=lo<=hi
    two=any(w[0] in(0,2) for w in R)
    if two: best=not ex
    else:
        f=[(w[5],np.log(w[1])) for w in R if w[0]==-1]; a=[(w[5],np.log(w[1])) for w in R if w[0]==1]; mean=lambda L: sum(n*x for n,x in L)/sum(n for n,x in L) if L else 0.
        best=not ex and mean(a)<mean(f)
    try: M=sp.Weibull.fit(**pack(R)); got=M.maximum in("verified","not proven","unverified")
    except Exception as e: got=type(e).__name__
    C[two,best,got]=C.get((two,best,got),0)+1
print(C)
