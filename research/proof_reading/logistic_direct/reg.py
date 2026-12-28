"""The solved logistic regressions beside the search and beside 60 digits or
more. PART SECONDS OUT; seeds 20261228, 2514, PART."""
import sys,time,warnings,json,collections
# (mpmath is needed)
import numpy as np, mpmath as mp, surpyval as sp
import surpyval.univariate.regression._fit_skeleton as K
part,secs,out=int(sys.argv[1]),float(sys.argv[2]),sys.argv[3]; rng=np.random.default_rng([20261228,2514,part]); m_=mp.mpf
FIT={"PO-LL":sp.PO(sp.LogLogistic) if hasattr(sp,"PO") else sp.LogLogisticPO,"PO-L":sp.LogisticPO,"AFT-LL":sp.AFT(sp.LogLogistic)}
psi=lambda z: mp.log1p(mp.exp(-z)); Fz=lambda z:1/(1+mp.exp(-z))
def look(rows,th):
    k=len(th); v=m_(0); g=mp.zeros(k,1); H=mp.zeros(k); b=th[0]
    def add(n,r,d1,d2):
        for i in range(k):
            g[i]+=n*d1*r[i]
            for j in range(k): H[i,j]+=n*d2*r[i]*r[j]
    for c,n,r,r2,ex in rows:
        z=mp.fsum(p*q for p,q in zip(r,th)); f=Fz(z)
        if c==0: v+=n*(psi(z)+psi(-z)-mp.log(b)+ex); add(n,r,2*f-1,2*f*(1-f)); g[0]-=n/b; H[0,0]+=n/b**2
        if c==1: v+=n*psi(-z); add(n,r,f,f*(1-f))
        if c==-1: v+=n*psi(z); add(n,r,f-1,f*(1-f))
        if c==2:
            t=r2[0]-r[0]; D=b*t; f2=Fz(z+D); v-=n*mp.log(f2-f); add(n,r,f,f*(1-f)); add(n,r2,f2-1,f2*(1-f2)); g[0]-=n*t/mp.expm1(D); H[0,0]+=n*t**2/(4*mp.sinh(D/2)**2)
    return v,g,H
cnt=collections.Counter(); bad=[]; worst=collections.defaultdict(float); tim=[]; k=0; end=time.time()+secs
while time.time()<end:
    k+=1; name=str(rng.choice(list(FIT))); F=FIT[name]; N=int(rng.choice([6,10,30,100])); q=int(rng.integers(1,4)); logged=name!="PO-L"
    kind=str(rng.choice(["plain","groups","each a column","far","nearly alike","aliased","separated","sizes","looked at","weak looks","gauge","from start"]))
    Z=rng.normal(size=(N,q)); 
    if kind in("groups","each a column"): g=rng.integers(0,q+1,N); Z=np.eye(q+1)[g][:,1:]
    if kind=="each a column": Z=np.eye(q+1)[g]
    if kind=="far": Z=Z+float(rng.choice([50,1e3,1e6]))
    if kind=="nearly alike": Z=np.column_stack([Z,Z[:,0]+1e-4*rng.normal(size=N)])
    if kind=="aliased": Z=np.column_stack([Z,Z[:,0]*2+1])
    if kind=="sizes": Z=Z*10.**rng.integers(-6,7,q)
    sd=Z.std(0)
    sd=np.where(sd<1e-12*np.abs(Z).max(),0,sd); eta=((Z-Z.mean(0))/np.where(sd>0,sd,1))@rng.normal(0,.5,Z.shape[1]); e=np.log(1/rng.random(N)-1)*.4+eta*.4
    if logged: x=np.exp(2+e)*float(rng.choice([1,1,1e-6,1e6]))
    else: x=5+4*e+float(rng.choice([0,0,-20,1e4]))
    c=rng.choice([0,0,0,1,-1,2],N); hi=x.copy()
    if kind in("looked at","weak looks"): 
        look_=np.quantile(x,rng.random(N)) if kind=="looked at" else rng.permutation(x); c=np.where(x<=look_,-1,1); x=look_; hi=x.copy()
    if kind=="separated": c=np.where(Z[:,0]>0,1,0) ; 
    if kind=="gauge": x=np.round(x,0 if not logged else None) if not logged else np.maximum(np.round(x/np.median(x)*5),1.); hi=x.copy()
    w2=c==2; hi=np.where(w2,x*float(rng.choice([1.0001,1.5,3])) if logged else x+float(rng.choice([1e-4,2,8])),x)
    if kind=="from start" and logged: w2=c==2; x=np.where(w2&(rng.random(N)<.5),0.,x)
    X=np.column_stack([x,hi]) if w2.any() else x; n=rng.integers(1,4,N)*int(rng.choice([1,1,1000]))
    kw={"center":True} if rng.random()<.2 else {}
    if rng.random()<.2: kw["w"]=np.exp(rng.normal(0,1,N))
    def fit():
        t=time.perf_counter()
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter("always")
            try: r=F.fit(X,Z,c=c,n=n,**kw)
            except Exception as E: r=E
        return r,time.perf_counter()-t,sorted({str(a.message)[:50] for a in W})
    a,ta,wa=fit(); keep=K._without_a_search; K._without_a_search=lambda *z:None; b,tb,wb=fit(); K._without_a_search=keep
    lab=lambda r: type(r).__name__ if isinstance(r,Exception) else ("solved " if r.optimizer=="direct" else "search ")+str(r.maximum)
    A,B=lab(a),lab(b); cnt[f"{kind}: {A} | {B}"]+=1; tim.append((A,B,N,ta,tb))
    if wa!=wb: bad.append((k,"warnings",kind,name,A,B,wa,wb))
    ex_a,ex_b=isinstance(a,Exception),isinstance(b,Exception)
    if ex_a!=ex_b or (ex_a and str(a)!=str(b)): bad.append((k,"refusal",kind,name,A,B,str(a)[:80] if ex_a else "",str(b)[:80] if ex_b else ""))
    if ex_a or ex_b: continue
    if "verified" in B and "unv" not in B and "verified" not in A: bad.append((k,"label",kind,name,A,B))
    S=float((n*(kw["w"] if "w" in kw else 1.)).sum()); sz=max(abs(b.neg_ll()),S)
    if a.neg_ll()>b.neg_ll()+1e-9*sz: bad.append((k,"lower than the search",kind,name,A,B,(a.neg_ll()-b.neg_ll())/sz))
    if not A.startswith("solved"): continue
    try:
        sa,sb=a.standard_errors(),b.standard_errors()
        with np.errstate(all="ignore"): rel=np.nanmax(np.abs(sa/sb-1)) if np.isfinite(sb).any() else 0
        if B.endswith(" verified") and rel>2e-3: bad.append((k,"se beside the search",kind,name,rel,b.maximum_gap))
        if (np.isnan(sa)!=np.isnan(sb)).any(): bad.append((k,"nan se",kind,name,sa.tolist(),sb.tolist()))
    except Exception as E: bad.append((k,"se refused",kind,name,str(E)[:80]))
    if kw or kind in("aliased","each a column") or N>30 or np.isnan(a.params).any() or np.linalg.matrix_rank(np.column_stack([np.ones(N),(Z-Z.mean(0))/np.where(sd>0,sd,1) if Z.shape[1]==len(sd) else Z]))<Z.shape[1]+1: continue
    # many digits
    mp.mp.dps=60; L=(lambda v: mp.log(m_(float(v)))) if logged else (lambda v: m_(float(v))); rows=[]
    for i in range(N):
        zz=[m_(float(t)) for t in Z[i]]; ci=int(c[i])
        if ci==2 and logged and x[i]==0: rows.append((-1,int(n[i]),[L(hi[i]),m_(1)]+zz,None,0)); continue
        rows.append((ci,int(n[i]),[L(x[i]),m_(1)]+zz,[L(hi[i]),m_(1)]+zz,L(x[i]) if logged else m_(0)))
    p=[m_(float(t)) for t in a.params]; loc=mp.log(p[0]) if logged else p[0]; b0=p[1] if logged else 1/p[1]; gg=[t*b0 for t in p[2:]] if name=="AFT-LL" else [-t for t in p[2:]]
    th=[b0,-b0*loc]+gg; v0,_,_=look(rows,th); t=list(th)
    for _ in range(30):
        if max(abs(u) for u in t)>1e200: break
        v,g,H=look(rows,t); h=mp.lu_solve(H,-g); lam=-(g.T*h)[0]; r=m_(1)
        while t[0]+r*h[0]<=0: r/=2
        t=[u+r*z for u,z in zip(t,h)]
        if abs(lam)<m_(10)**-45: break
    v,g,H=look(rows,t); short=float(v0-v); worst["short/size"]=max(worst["short/size"],short/sz); worst["value"]=max(worst["value"],abs(float(v0)-a.neg_ll())/sz)
    if short>a.maximum_gap*1.001 : bad.append((k,"gap",kind,name,short,a.maximum_gap,sz))
    if abs(float(v0)-a.neg_ll())>1e-10*sz: bad.append((k,"value",kind,name,abs(float(v0)-a.neg_ll())/sz))
    kk=len(t); J=mp.zeros(kk); b1,a1=t[0],t[1]; lo=-a1/b1       # derivative of (first, second, coefs) in (b,a,g)
    if logged: J[0,0]=mp.exp(lo)*a1/b1**2; J[0,1]=-mp.exp(lo)/b1; J[1,0]=1
    else: J[0,0]=a1/b1**2; J[0,1]=-1/b1; J[1,0]=-1/b1**2
    for j in range(2,kk):
        if name=="AFT-LL": J[j,j]=1/b1; J[j,0]=-t[j]/b1**2
        else: J[j,j]=m_(-1)
    V=J*(H**-1)*J.T; Cv=a.covariance(); e_=max(abs(float((m_(float(Cv[i,j]))-V[i,j])/mp.sqrt(V[i,i]*V[j,j]))) for i in range(kk) for j in range(kk)); worst["cov"]=max(worst["cov"],e_)
    if e_>1e-6: bad.append((k,"cov",kind,name,e_))
json.dump(dict(k=k,cnt=cnt,bad=bad,tim=tim),open(out,"w"),default=str)
print(sp.__file__,k,dict(worst)); [print("  ",u,v) for u,v in sorted(cnt.items())]; print(len(bad),collections.Counter(z[1] for z in bad)); seen=collections.Counter()
for z in bad:
    seen[z[1],z[2]]+=1
    if seen[z[1],z[2]]<=2: print(str(z)[:420])
t=np.array([(z[3],z[4]) for z in tim]); print("time",np.median(t,0),t.max(0)); z=[q for q in tim if not q[0].startswith("solved")]; print("not solved",np.sum([q[3] for q in z]),np.sum([q[4] for q in z]))
