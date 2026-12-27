exec(open("s8.py").read().split("for nm in(")[0])
from surpyval.multivariate import BivariateTurnbull
for d in(A,B):
    m=sp.CrowAMSAA.fit(**d); print(np.array(m.params),m.standard_errors() if hasattr(m,"standard_errors") else "", np.round(m.cif_cb([5.,10.]),6).tolist() if hasattr(m,"cif_cb") else np.round(m.cb([5.,10.]),6).tolist(),-m.neg_ll() if callable(getattr(m,"neg_ll",None)) else "")
# bivariate Turnbull
n=30; g=np.random.default_rng(8); X=np.round(g.weibull(1.7,(n,2))*8+2,1); c=np.zeros((n,2),int); 
for kind in("L","R"):
    t=np.full((n,2,2),[-inf,inf]); c[:]=0; k=np.arange(n)%3==0
    if kind=="L": c[k,1]=-1; t[k,1,0]=np.round(X[k,1]*.5,1)
    else: c[k,1]=1; t[k,1,1]=np.round(X[k,1]*1.6,1)
    xl,xr=X.copy(),X.copy(); C=c.copy(); C[k,1]=2
    if kind=="L": xl[k,1]=t[k,1,0]
    else: xr[k,1]=t[k,1,1]
    P_=np.array([[4.,4],[8,6],[6,10],[10,10]])
    r=[]
    for kw in(dict(x=X,c=c,t=t),dict(x=X,c=C,xl=xl,xr=xr,t=t)):
        try: m=BivariateTurnbull.fit(**kw); r.append(np.round(m.sf(P_),5).tolist())
        except Exception as e: r.append(repr(e)[:260])
    print("BivariateTurnbull",kind,r)
g=np.random.default_rng(3); n=30
for kind in("L","R"):
    a,b,Z=rows(kind,n=n,seed=11); mk_=[{0.:2.+.3*g.normal(),1.:2.2+.3*g.normal()} for _ in range(n)]
    for nm in("WeibullJointPH","WeibullJointAFT"):
        r=[]
        for d in(a,b):
            try: m=getattr(sp,nm).fit(**d,markers=mk_,how="two-stage"); r.append(np.round(m.params,6).tolist())
            except Exception as e: r.append(repr(e)[:200])
        print(nm,"two-stage",kind,r[0]==r[1],r[0] if r[0]==r[1] else r)
