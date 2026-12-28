"""Weights by all rows: each fit against the search made inside by_a_search,
against a value of the weighted likelihood of this script's own, and against
a Nelder-Mead from the fit. Seeds fixed: 20261228 + part."""
import sys, warnings, time, collections, json
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
import surpyval as sp
from contextlib import nullcontext
warnings.simplefilter("ignore")
part, secs, out = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
rng = np.random.default_rng([20261228, part])
def parts(name, x, p):
    a, b = p
    if name == "Weibull": z=(x/a)**b; return np.log(b/a)+(b-1)*np.log(x/a)-z, -z
    if name == "Gompertz":  # b-law: h = rate e^(shape x)
        z = b*np.expm1(a*x)/a if a else b*x; return np.log(b)+a*x-z, -z
    if name == "Gumbel": z=(x-a)/b; return z-np.exp(z)-np.log(b), -np.exp(z)
    if name == "GumbelLEV":
        z=(x-a)/b; return -z-np.exp(-z)-np.log(b), np.log(-np.expm1(-np.exp(-z)))
    y = np.log(x) if name=="LogNormal" else x; z=(y-a)/b
    return norm.logpdf(z)-np.log(b)-(np.log(x) if name=="LogNormal" else 0), norm.logsf(z)
def cdf(name,x,p):
    with np.errstate(all="ignore"):
        if name=="GumbelLEV": return -np.exp(-(x-p[0])/p[1])
        if name in("Normal","LogNormal"):
            y=np.log(x) if name=="LogNormal" else x; return norm.logcdf((y-p[0])/p[1])
        return np.log(-np.expm1(parts(name,x,p)[1]))
def ll(name,d,p,f0=0.0):
    x,c,n,w,tl=d
    W=n*w*(n.sum()/np.sum(n*w)); t=0.0
    with np.errstate(all="ignore"):
        z=(x==0)&(c==0)&(f0>0)
        q=~z
        if z.any():
            left=c==-1
            t+=W[z].sum()*np.log(f0)+W[q&~left].sum()*np.log1p(-f0)
            if left.any(): t+=np.sum(W[left]*np.log(f0+(1-f0)*np.exp(cdf(name,x[left],p))))
            q=q&~left
        d0,s0=parts(name,x[q],p)
        v=np.where(c[q]==0,d0,np.where(c[q]==1,s0,cdf(name,x[q],p)))
        t+=np.sum(W[q]*v)
        L=np.isfinite(tl)&(tl>-np.inf)
        if L.any(): t-=np.sum(W[L]*parts(name,tl[L],p)[1])
    return t
cnt=collections.Counter(); bad=[]; end=time.time()+secs; k=0
while time.time()<end:
    k+=1
    name=rng.choice(["Weibull","Gompertz","Gumbel","GumbelLEV","Normal","LogNormal"])
    m=int(rng.integers(2,12)); life=name in("Weibull","Gompertz","LogNormal")
    x=np.round(rng.weibull(rng.choice([.8,2,4]),m)*10+.1,int(rng.integers(0,3))); x=np.maximum(x,.1)
    if not life: x=x-5
    other=-1 if name=="GumbelLEV" else 1
    c=np.where(rng.random(m)<rng.choice([0,.3,.6]),other,0)
    if name in("Normal","LogNormal") and rng.random()<.4: c=np.where((c==1)&(rng.random(m)<.5),-1,c)
    if not (c==0).sum()>=2: cnt["skipped"]+=1; continue
    n=rng.integers(1,4,m).astype(int)
    kind=rng.choice(["apart","same","nearly","one"])
    base=float(rng.choice([1,2.5,1e-3,1e4]))
    w=np.full(m,base)
    if kind=="apart": w=base*np.exp(rng.normal(0,rng.choice([.3,1,3]),m))
    if kind=="nearly": w=base*(1+1e-9*rng.normal(size=m))
    if kind=="one": w[rng.integers(m)]*=float(rng.choice([1.5,20]))
    tl=np.full(m,-np.inf); kw={}; zi=False
    r=rng.random()
    if r<.3 and name!="GumbelLEV" :
        L=rng.random(m)<.5; L&=c!=-1
        tl=np.where(L,np.round(x-rng.random(m)*(x if life else 8)*.9,3),tl); tl=np.where(L&(tl>=x),-np.inf,tl)
        if life: tl=np.where(tl<=0,-np.inf,tl)
        kw["tl"]=tl
    elif r<.55 and life:
        zi=True; x=np.append(x,0.0); c=np.append(c,0); n=np.append(n,int(rng.integers(1,4))); w=np.append(w,w[0] if kind!="apart" else base*3); tl=np.append(tl,-np.inf); kw["zi"]=True
    d=(x,c,n.astype(float),w,tl)
    def go(**k2):
        try:
            return getattr(sp,name).fit(x,c=c,n=n,**k2,**kw)
        except Exception as e: return e
    M=go(w=w)
    allsame=np.ptp(w)==0
    if isinstance(M,Exception):
        cnt[f"refused {type(M).__name__}"]+=1
        continue
    p=M.params; f0=float(M.f0) if zi else 0.
    key=(kind,M.optimizer=="direct",str(M.maximum)); cnt[" ".join(map(str,key))]+=1
    if M.optimizer=="direct" and not allsame: bad.append((k,"DIRECT with weights apart",name))
    mine=ll(name,d,p,f0); scale=np.sum(n*w)/n.sum(); given=-float(M.neg_ll())/scale
    if not abs(mine-given)<1e-6*max(1,abs(given)): bad.append((k,"value",name,mine,given,p.tolist()))
    free=(lambda q:-ll(name,d,(q[0],np.exp(q[1])) if name!="Weibull" else np.exp(q),f0))
    s0=[p[0],np.log(p[1])] if name!="Weibull" else np.log(p)
    st=np.array([[0,0],[.05*max(1,abs(s0[0])) if name!="Gompertz" else .02,0],[0,.05]])+s0
    r2=minimize(free,s0,method="Nelder-Mead",options=dict(initial_simplex=st,xatol=1e-10,fatol=1e-12,maxiter=600))
    if -r2.fun>mine+max(1e-6, (M.maximum_gap or 0)/scale*1.01+1e-9): bad.append((k,"higher nearby",name,kind,str(M.maximum),-r2.fun-mine,p.tolist(),M.optimizer))
    if allsame:
        B=go()
        if isinstance(B,Exception): bad.append((k,"plain refused",name)); continue
        dp=np.max(np.abs(B.params-p)/np.maximum(1e-300,np.abs(p)))
        if dp>1e-9 or B.maximum!=M.maximum or (B.optimizer=="direct")!=(M.optimizer=="direct"): bad.append((k,"same w not the plain fit",name,dp,str(B.maximum),str(M.maximum)))
        if B.maximum_gap is not None and M.maximum_gap is not None and not np.isclose(M.maximum_gap,B.maximum_gap*scale,rtol=1e-6): cnt["gap differs"]+=1; bad.append((k,"gap",B.maximum_gap*scale,M.maximum_gap))
        if base==1.0: pass
        # weights scale does not matter for the robust covariance; hess_inv scales
        if B.hess_inv is not None and M.hess_inv is not None and not np.allclose(M.hess_inv,np.asarray(B.hess_inv)/scale,rtol=1e-5): bad.append((k,"hess_inv",name,M.optimizer))
        try: from surpyval.univariate.parametric.fitters.direct_shape import by_a_search
        except ImportError: by_a_search=nullcontext
        with by_a_search(): S=go(w=w)
        if not isinstance(S,Exception) and S.maximum=="verified" and M.maximum=="verified":
            def cv(m):
                try: return np.asarray(m.covariance())
                except ValueError: return np.full((2,2),-1.)
            a,b=cv(M),cv(S)
            if (a[0,0]==-1) or (b[0,0]==-1):
                cnt["no cov direct/search %d/%d"%(a[0,0]==-1,b[0,0]==-1)]+=1
                if (a[0,0]==-1)!=(b[0,0]==-1): bad.append((k,"cov one only",name,M.optimizer,x.tolist(),c.tolist(),n.tolist(),zi,tl.tolist(),float(w[0])))
            elif not np.allclose(a,b,rtol=1e-3,atol=1e-8*np.max(np.abs(b))): bad.append((k,"robust cov",name,a.tolist(),b.tolist(),M.optimizer))
json.dump(dict(k=k,cnt=dict(cnt),bad=bad),open(out,"w"),default=str)
print(sp.__file__,k,dict(cnt)); [print(b) for b in bad[:15]]; print(len(bad))
