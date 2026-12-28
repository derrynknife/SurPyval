import warnings,sys,time,numpy as np,surpyval as sp,collections; warnings.simplefilter("ignore"); C=collections.Counter(); print(sp.__file__)
M={"Normal":"Normal","Logistic":"Logistic","Gumbel":"GumbelLEV","GumbelLEV":"Gumbel"}
for s in (27,57,93,171,363,459,477,525,651,741,747,1245,1269,1377,1443,1785,1821,1827,2079,2187,112,238,262,760,856,928,964,994):
    r=np.random.default_rng([135,s]); nm=("Logistic","Normal","Logistic","Gumbel","Logistic","GumbelLEV")[(s//3)%6]; n=int(r.integers(4,12)); x=np.round(r.uniform(-9,9,n)+r.choice([0,6])*(r.random(n)<.5),1); c=r.choice([0,0,0,1,-1],n); E=float(r.choice([1e5,1e8,1e13,1e18]))
    tl=np.where(r.random(n)<.7,-E,-np.inf); tr=np.where(r.random(n)<r.choice([0,.5]),np.round(x+r.uniform(.3,6,n),1),np.inf)
    try: a=getattr(sp,nm).fit(x,c=c,t=np.c_[tl,tr]).maximum
    except Exception as e: a=type(e).__name__
    try: b=getattr(sp,M[nm]).fit(-x,c=-c,t=np.c_[-tr,-tl]).maximum; b0=getattr(sp,M[nm]).fit(-x,c=-c,t=np.c_[-tr,np.full(n,np.inf)]).maximum
    except Exception as e: b=b0=type(e).__name__
    C["far start "+a,"far end "+b,"mirrored without the end "+b0]+=1
for k in C.items(): print(k)
