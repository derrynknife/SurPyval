"""The solved Logistic and LogLogistic beside the search and 80 digits.
PART SECONDS OUT; seeds 20261228, 2515, PART."""
import sys,time,warnings,json,collections
# (mpmath is needed)
import numpy as np, mpmath as mp, surpyval as sp
import surpyval.univariate.parametric.fitters.mle
M_=sys.modules["surpyval.univariate.parametric.fitters.mle"]; mp.mp.dps=80; m_=mp.mpf
part,secs,out=int(sys.argv[1]),float(sys.argv[2]),sys.argv[3]; rng=np.random.default_rng([20261228,2515,part])
psi=lambda z: mp.log1p(mp.exp(-z)); Fz=lambda z:1/(1+mp.exp(-z))
def look(rows,b,a):
    v=m_(0); g=[m_(0)]*2; H=[m_(0)]*3
    def add(n,y,d1,d2): g[0]+=n*d1*y; g[1]+=n*d1; H[0]+=n*d2*y*y; H[1]+=n*d2*y; H[2]+=n*d2
    for c,n,y,y2 in rows:
        z=b*y+a; f=Fz(z)
        if c==0: v+=n*(psi(z)+psi(-z)-mp.log(b)); add(n,y,2*f-1,2*f*(1-f)); g[0]-=n/b; H[0]+=n/b**2
        if c==1: v+=n*psi(-z); add(n,y,f,f*(1-f))
        if c==-1: v+=n*psi(z); add(n,y,f-1,f*(1-f))
        if c==2:
            t=y2-y; D=b*t; f2=Fz(z+D); v+=n*(psi(z+D)+psi(-z)-mp.log(-mp.expm1(-D))); add(n,y,f,f*(1-f)); add(n,y2,f2-1,f2*(1-f2)); g[0]-=n*t/mp.expm1(D); H[0]+=n*t**2/(4*mp.sinh(D/2)**2)
    return v,mp.matrix(g),mp.matrix([[H[0],H[1]],[H[1],H[2]]])
cnt=collections.Counter(); bad=[]; W=collections.defaultdict(float); tim=[]; k=0; end=time.time()+secs
while time.time()<end:
    k+=1; law=str(rng.choice(["Logistic","LogLogistic"])); LL=law=="LogLogistic"; N=int(rng.choice([1,2,3,5,10,40,300])); F=getattr(sp,law)
    kind=str(rng.choice(["plain","complete","one age","one failure","looked at","weak looks","ranges","narrow ranges","wide ranges","running late","far","zeros","from start","gauge","separated ranges","silent"]))
    e=np.log(1/rng.random(N)-1)*float(rng.choice([.05,.4,2])); x=np.exp(2+e) if LL else 5+3*e; c=rng.choice([0,0,0,1,-1,2],N); 
    if kind=="complete": c[:]=0
    if kind=="one age": x[:]=x[0]; c=rng.choice([0,0,1,-1],N); x=np.where(c==1,x*float(rng.choice([.5,1])) if LL else x-float(rng.choice([0,1])),x)
    if kind=="one failure": c=rng.choice([1,-1],N); c[0]=0
    if kind in("looked at","weak looks"): L=np.quantile(x,rng.random(N)) if kind=="looked at" else rng.permutation(x); c=np.where(x<=L,-1,1); x=L
    if kind in("ranges","narrow ranges","wide ranges","from start","separated ranges"): c=rng.choice([2,2,2,0,1],N); c[0]=2
    if kind=="separated ranges": c[:]=2
    if kind=="running late": c=np.where(x>np.median(x),1,0); x=np.where(c==1,x*50 if LL else x+100,x)
    if kind=="far": x=x+(0 if LL else float(rng.choice([1e6,-1e4])));  x=x*(1e8 if LL else 1)
    if kind=="gauge": x=np.maximum(np.round(x),1.)
    wd={"narrow ranges":1e-6,"wide ranges":50.}.get(kind,float(rng.choice([.1,1.,4]))); hi=np.where(c==2,x*(1+wd) if LL else x+wd,x)
    if kind=="from start" and LL: x=np.where(c==2,0.,x)
    if kind=="silent" and LL and N>2: x[-1]=0; hi[-1]=0; c[-1]=1
    u=float(rng.choice([1,1,1,1e-6,1e6])); x,hi=x*u,hi*u; n=rng.integers(1,4,N)*int(rng.choice([1,1,1,1000,10**7])); kw={}
    if kind=="zeros":
        if not LL: continue
        c=np.where((c==0)|(c==1),c,0); hi=x.copy(); x=np.append(x,0.); hi=np.append(hi,0.); c=np.append(c,0); n=np.append(n,2); kw["zi"]=True
        if rng.random()<.5: kw["tl"]=np.where(np.arange(N+1)<N//2,x*.5,-np.inf)
    if rng.random()<.1: kw["w"]=np.full(len(x),2.5)
    X=np.column_stack([x,hi]) if (c==2).any() else x
    def fit():
        t=time.perf_counter()
        with warnings.catch_warnings(record=True) as Q:
            warnings.simplefilter("always")
            try: r=F.fit(X,c=c,n=n,**kw)
            except Exception as E: r=E
        return r,time.perf_counter()-t,sorted({str(a.message)[:60] for a in Q})
    a,ta,wa=fit(); keep=M_._without_a_search; M_._without_a_search=lambda m:None; b,tb,wb=fit(); M_._without_a_search=keep
    lab=lambda r: type(r).__name__ if isinstance(r,Exception) else ("solved " if r.optimizer=="direct" else "search ")+str(r.maximum)
    A,B=lab(a),lab(b); cnt[f"{kind}: {A} | {B}"]+=1; tim.append((A,B,len(x),ta,tb))
    if wa!=wb: bad.append((k,"warnings",kind,law,A,B,wa,wb))
    xa,xb=isinstance(a,Exception),isinstance(b,Exception)
    if xa!=xb or (xa and str(a)!=str(b)): bad.append((k,"refusal",kind,law,A,B,str(a)[:90] if xa else "",str(b)[:90] if xb else ""))
    if xa or xb: continue
    if B=="search verified" and "verified" not in A: bad.append((k,"label",kind,law,A,B))
    sz=max(abs(b.neg_ll()),float(n.sum())*(2.5 if "w" in kw else 1)); up=(a.neg_ll()-b.neg_ll())/sz
    if up>1e-9: bad.append((k,"lower than the search",kind,law,A,B,up))
    if not A.startswith("solved"): continue
    sa,sb=a.standard_errors() if "w" not in kw else np.zeros(1),b.standard_errors() if "w" not in kw else np.zeros(1)
    if "w" not in kw and np.max(np.abs(sa/sb-1))>3e-3: bad.append((k,"se beside the search",kind,law,sa.tolist(),sb.tolist(),b.maximum_gap))
    if "w" in kw or "tl" in kw or len(x)>50: continue
    rows=[]; ex=m_(0); Lg=(lambda v: mp.log(m_(float(v)))) if LL else (lambda v: m_(float(v))); z0=0
    for xx,hh,cc,nn in zip(x,hi,c,n):
        nn=int(nn)
        if LL and xx==0 and cc==1: continue
        if LL and xx==0 and cc==0: z0+=nn; continue
        if LL and xx==0 and cc==2: rows.append((-1,nn,Lg(hh),0)); continue
        rows.append((int(cc),nn,Lg(xx),Lg(hh)))
        if cc==0 and LL: ex+=nn*Lg(xx)
    if z0: ot=int(n.sum())-z0; ex-=z0*mp.log(m_(z0)/(z0+ot))+ot*mp.log(m_(ot)/(z0+ot))
    p=[m_(float(q)) for q in a.params]; b0,a0=(p[1],-p[1]*mp.log(p[0])) if LL else (1/p[1],-p[0]/p[1]); v0=look(rows,b0,a0)[0]; bb,aa=b0,a0
    for _ in range(40):
        v,g,H=look(rows,bb,aa); h=mp.lu_solve(H,-g); lam=-(g.T*h)[0]; r=m_(1)
        while bb+r*h[0]<=0: r/=2
        bb,aa=bb+r*h[0],aa+r*h[1]
        if abs(lam)<m_(10)**-60: break
    v,g,H=look(rows,bb,aa); short=float(v0-v); W["short/size"]=max(W["short/size"],short/sz); dv=abs(float(v0+ex)-a.neg_ll())/sz; W["value"]=max(W["value"],dv)
    if short>a.maximum_gap*1.001: bad.append((k,"gap",kind,law,short,a.maximum_gap,sz))
    if dv>1e-10: bad.append((k,"value",kind,law,dv))
    pl=-aa/bb; J=mp.matrix([[mp.exp(pl)*aa/bb**2,-mp.exp(pl)/bb],[1,0]]) if LL else mp.matrix([[aa/bb**2,-1/bb],[-1/bb**2,0]]); V=J*H**-1*J.T; C=a.covariance(); d=max(abs(float((m_(float(C[i,j]))-V[i,j])/mp.sqrt(V[i,i]*V[j,j]))) for i in(0,1) for j in(0,1)); W["cov"]=max(W["cov"],d)
    if d>1e-7: bad.append((k,"cov",kind,law,d))
json.dump(dict(k=k,cnt=cnt,bad=bad,tim=tim),open(out,"w"),default=str)
print(sp.__file__,k,dict(W)); 
if part==0: [print("  ",u,v) for u,v in sorted(cnt.items())]
print(len(bad),collections.Counter(z[1] for z in bad)); seen=collections.Counter()
for z in bad:
    seen[z[1],z[2]]+=1
    if seen[z[1],z[2]]<=2: print(str(z)[:420])
t=np.array([(z[3],z[4]) for z in tim]); print("time",np.median(t,0),t.max(0)); z=[q for q in tim if not q[0].startswith("solved")]; print("not solved",np.sum([q[3] for q in z]),np.sum([q[4] for q in z]))
