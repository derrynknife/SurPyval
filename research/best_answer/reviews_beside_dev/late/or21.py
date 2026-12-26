"""_late_existence.has_maximum against the definitions of Theorems 20 and 21, my own programme: data with ties, single units, groups partly late, counts, covariates that repeat groups."""
import sys,itertools,time,collections,numpy as np
from scipy.optimize import linprog
from surpyval.univariate.regression.frailty._late_existence import has_maximum
r=np.random.default_rng([9040,int(sys.argv[1])]); C=collections.Counter(); t0=time.time(); bad=[]; over=[]
def cone(ub,eq,d,shape,rising):
    """A v != 0 with ub v <= 0, eq v = 0, shape >= 0 (= 1 if rising)?"""
    b=[(-1,1)]*d
    if shape is not None: b[shape]=(0,1)
    for j in ([shape] if rising else range(d)):
        for s in ((1,) if rising else (1,-1)):
            c=np.zeros(d); c[j]=-s; q=linprog(c,A_ub=np.array(ub) if len(ub) else None,b_ub=np.zeros(len(ub)) if len(ub) else None,A_eq=np.array(eq) if len(eq) else None,b_eq=np.zeros(len(eq)) if len(eq) else None,bounds=b,method="highs")
            if q.status==0 and -q.fun>1e-7: return q.x
    return None
def atom(x,z,shaped): return np.r_[1.,([np.log(x)] if shaped else []),z]
while time.time()-t0<170:
    G=int(r.integers(1,5)); sz=r.integers(1,4,G); inv=np.repeat(np.arange(G),sz); m=inv.size; p=int(r.integers(0,3)); shaped=bool(r.random()<.65)
    x=r.choice([1.,2.,3.,4.,6.,9.],m); 
    if r.random()<.4: x=x[np.unique(inv,return_index=True)[1]][inv]*np.where(r.random(m)<.3,.5,1.)
    c=(r.random(m)<r.choice([.2,.5])).astype(int); lateg=r.random(G)<r.choice([.4,.7]); tl=np.where(lateg[inv]&(r.random(m)<.7),x*r.choice([.1,.5,.9],m),0.)
    kind=r.integers(3); Z=(r.integers(0,2,(m,p))*1. if kind==0 else r.integers(0,2,(G,p))[inv]*1. if kind==1 else np.round(r.normal(size=(m,p)),1)); n=r.choice([1.,1.,3.],m)
    a=has_maximum(x,c,n,tl,Z,inv,shaped,"gamma"); C[a[0]]+=1
    d=1+shaped+p; sh=1 if shaped else None; X=np.array([atom(x[i],Z[i],shaped) for i in range(m)]); late=tl>0; T={i:atom(tl[i],Z[i],shaped) for i in np.flatnonzero(late)}
    fail=c==0; ok=fail.any() and not (shaped and late[fail].all())
    # span
    if np.linalg.matrix_rank(np.vstack([X,*T.values()]))<d: ok=None
    esc=None
    if ok:
        opts=[[None]+[i for i in T if inv[i]==g] for g in range(G)]
        for ch in itertools.product(*opts):
            ub,eq=[],[]
            for g in range(G):
                top=np.zeros(d) if ch[g] is None else T[ch[g]]; mem=np.flatnonzero(inv==g); f=[i for i in mem if fail[i]]
                if ch[g] is not None: ub.append(-T[ch[g]])
                for i in mem: ub.append(X[i]-top)
                if f:
                    ub.append(-X[f[0]]); eq+= [X[i]-X[f[0]] for i in f[1:]]; ub+=[X[i]-X[f[0]] for i in mem if not fail[i]]
            esc=cone(ub,eq,d,sh,False)
            if esc is not None: break
    gat=None
    if ok and shaped:
        ub=[X[j]-X[i] for g in range(G) for i in np.flatnonzero((inv==g)&fail) for j in np.flatnonzero(inv==g)]
        gat=cone([u for u in ub if np.any(u)],[],d,sh,True)
    truth=bool(ok) and esc is None and gat is None
    if a[0] is True and not truth: C["WRONG"]+=1; bad.append((x.tolist(),c.tolist(),tl.tolist(),Z.tolist(),inv.tolist(),shaped,"escapes" if esc is not None else "gathers" if gat is not None else ok))
    if a[0] is None and truth: C["not said though it holds"]+=1; C["  "+a[1][:50]]+=1
    if a[0] is None and not truth: C["rightly none"]+=1
print(dict(C)); print(bad[:3])
