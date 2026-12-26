"""Own likelihoods (nothing from surpyval's proof modules) and a multi-start search."""
import numpy as np
from scipy import special as sc, stats
from scipy.optimize import minimize
def l1m(a): # log(1-exp(a)), a<=0
    a=np.minimum(a,0); 
    return np.where(a>-0.6931,np.log(-np.expm1(a)),np.log1p(-np.exp(a)))
def diff(la,lb): # log(exp la - exp lb)
    return np.where(np.isneginf(lb),la,la+l1m(np.minimum(lb-la,-0.0)))
def weights(d):
    n=np.asarray(d['n'],float); w=d.get('w')
    if w is None: return n,1.0
    nw=n*np.asarray(w,float); s=nw.sum()/n.sum(); return nw/s,s
class LL:
    def __init__(s,fam,d,p0=None):
        s.fam=fam; s.d=d; s.n,s.scale=weights(d); o=d['opt']
        c=d['c']; xl,xr=np.asarray(d['xl'],float),np.asarray(d['xr'],float)
        s.zero=(c==0)&(xr==0)&bool(o.get('zi')); s.zi=bool(o.get('zi')); s.lfp=bool(o.get('lfp'))
        disc=fam!='H'
        s.exact=(c==0)&(not disc)
        s.lo=np.where(c==0,xl-1 if disc else xl,np.where(c==-1,-1.,xl)); s.hi=np.where(c==1,np.inf,xr)
        s.lo=np.where((c==2)&(xl<=0),-1.,s.lo)  # an interval from 0
        s.lo=np.where((c==0)&(s.lo<=0)&disc,0.,s.lo)
        s.tl=np.asarray(d['tl'],float) if d.get('tl') is not None else None
        s.tr=np.asarray(d['tr'],float) if d.get('tr') is not None else None
        s.fixed=o.get('fixed') or {}
    # base law: log sf and log cdf at ages
    def laws(s,x,P):
        x=np.asarray(x,float); f=s.fam; pos=(x>0)&np.isfinite(x); X=np.where(pos,x,1.0)
        with np.errstate(all='ignore'):
            if f=='NB':
                r,p=P; y=X  # K>x  <=> Y>=x
                S=sc.betaincc(r,y,p) if p>.5 else sc.betainc(y,r,1-p); C=sc.betainc(r,y,p)
                ls,lc=np.log(S),np.log(C)
            elif f=='BG':
                a,b=P; ls=sc.gammaln(b+X)-sc.gammaln(b)+sc.gammaln(a+b)-sc.gammaln(a+b+X)
                if a+b>1e4:
                    M=int(X.max()); j=np.arange(M); cs=np.concatenate([[0],np.cumsum(np.log1p(-a/(a+b+j)))]); ls=cs[X.astype(int)]
                lc=l1m(ls)
            elif f=='H':
                a,b=sorted(P); u=(b-a)*X
                ls=-a*X+np.log(1+a*X*np.where(u>0,-np.expm1(-u)/np.where(u>0,u,1),1.)); lc=l1m(ls)
                # small ages
                sm=b*X<1e-3; lc=np.where(sm,np.log(a*b*X*X/2)-(a+b)*X/3,lc)
            else:
                D={'Weibull':lambda:( -(X/P[0])**P[1], None),'Exponential':lambda:(-P[0]*X,None),'Rayleigh':lambda:(-X*X/(2*P[0]**2),None)}
                if f in D: ls=D[f]()[0]; lc=l1m(ls)
                elif f=='LogNormal': z=(np.log(X)-P[0])/P[1]; ls,lc=sc.log_ndtr(-z),sc.log_ndtr(z)
                elif f=='LogLogistic': z=P[1]*np.log(X/P[0]); ls,lc=-np.logaddexp(0,z),-np.logaddexp(0,-z)
                elif f=='BirnbaumSaunders': z=(np.sqrt(X/P[0])-np.sqrt(P[0]/X))/P[1]; ls,lc=sc.log_ndtr(-z),sc.log_ndtr(z)
                elif f=='Gamma': ls,lc=np.log(sc.gammaincc(P[0],P[1]*X)),np.log(sc.gammainc(P[0],P[1]*X))
        ls=np.where(x<=0,0.,np.where(np.isinf(x),-np.inf,ls)); lc=np.where(x<=0,-np.inf,np.where(np.isinf(x),0.,lc))
        return ls,lc
    def between(s,lo,hi,P):
        a,b=s.laws(lo,P),s.laws(hi,P)
        with np.errstate(all='ignore'):
            up=diff(a[0],b[0]); dn=diff(b[1],a[1])
            return np.where(a[0]<np.log(.5),up,dn)
    def __call__(s,P,p=1.0,f0=0.0):
        P=np.asarray(P,float)
        with np.errstate(all='ignore'):
            lo=np.maximum(s.lo,0); lo=lo if s.tl is None else np.maximum(lo,s.tl); v=s.between(lo,s.hi,P)
            if s.fam=='H':
                a,b=sorted(P); u=(b-a)*s.hi
                den=np.log(a)+np.log(b)-a*s.hi+np.log(s.hi)+np.log(np.where(u>0,-np.expm1(-u)/np.where(u>0,u,1),1.))
                v=np.where(s.exact,den,v)
            if s.lfp:
                run=np.isinf(s.hi); v=np.where(run,np.logaddexp(np.log1p(-p),np.log(p)+v),np.log(p)+v)
            if s.zi:
                q=np.log1p(-f0)+v
                full=(s.lo<0)  # reaches down to 0: counts the zeros
                q=np.where(full,np.logaddexp(np.log(f0) if f0>0 else -np.inf,q),q)
                v=np.where(s.zero,np.log(f0) if f0>0 else -np.inf,q)
            if s.tl is not None or s.tr is not None:
                tl=s.tl if s.tl is not None else np.zeros(len(v)); tr=s.tr if s.tr is not None else np.full(len(v),np.inf)
                v=v-s.between(tl,tr,P)
            t=float(np.sum(s.n*np.where(s.n>0,v,0)))
        return t if np.isfinite(t) else -np.inf
def names(fam,d):
    if fam=='NB': return ['r','p'],['pos','unit']
    if fam=='BG': return ['a','b'],['pos','pos']
    if fam=='H': return ['x','y'],['pos','pos']
    f=d['fam']; return {'Weibull':(['alpha','beta'],['pos']*2),'LogNormal':(['mu','sigma'],['real','pos']),'LogLogistic':(['alpha','beta'],['pos']*2),
      'Exponential':(['failure_rate'],['pos']),'Rayleigh':(['sigma'],['pos']),'BirnbaumSaunders':(['beta','alpha'],['pos']*2),'Gamma':(['alpha','beta'],['pos']*2)}[f]
def search(fam,d,params=None,p=1.,f0=0.,starts=14,seed=5):
    """(best ll scaled weights, natural parameters incl p,f0)"""
    law=d['fam'] if fam=='D' else fam; L=LL(law,d); nm,ty=names(fam,d)
    if law=='BirnbaumSaunders':
        import surpyval as sp; nm=sp.BirnbaumSaunders.parameter_names; bs=nm.index('alpha')
    held=[L.fixed.get(q) for q in nm]; ty=list(ty)+(['share'] if L.lfp else [])+(['share'] if L.zi else []); held+= [None]*(len(ty)-len(held))
    k=len(nm)
    def nat(v):
        if fam=='BG' and not L.fixed: # in log(a+b), logit mean
            s=np.exp(np.clip(v[0],-300,40)); m=sc.expit(v[1]); base=[s*m,s*sc.expit(-v[1])]; rest=v[2:]; tt=ty[2:]
            out=[max(q,1e-300) for q in base]
        elif fam=='NB' and not L.fixed:
            r=np.exp(np.clip(v[0],-300,30)); m=np.exp(np.clip(v[1],-300,300)); out=[r,r/(r+m)]; rest=v[2:]; tt=ty[2:]
        else: out=[]; rest=v; tt=ty
        i=0
        for q,t in zip(rest,tt):
            h=held[len(out)]; 
            out.append(h if h is not None else np.exp(np.clip(q,-300,300)) if t=='pos' else q if t=='real' else sc.expit(q))
        return out
    def f(v):
        o=nat(v); P=o[:k]; e=o[k:]; pp=e[0] if L.lfp else 1.; ff=e[-1] if L.zi else 0.
        if law=='BirnbaumSaunders': P=[P[1-bs],P[bs]]
        q=L(P,pp,ff); return -q if q>-1e300 else 1e300
    def inv(P,pp,ff):
        P=[float(q) for q in P]
        with np.errstate(all='ignore'):
            if fam=='BG' and not L.fixed: v=[np.log(P[0]+P[1]),np.log(P[0]/P[1])]
            elif fam=='NB' and not L.fixed: v=[np.log(P[0]),np.log(P[0]*(1-P[1])/P[1])]
            else: v=[np.log(q) if t=='pos' else q if t=='real' else sc.logit(q) for q,t in zip(P,ty)]
            if L.lfp: v.append(np.clip(sc.logit(pp),-30,30))
            if L.zi: v.append(np.clip(sc.logit(ff),-30,30))
        return np.array(v,float)
    rng=np.random.default_rng([991,seed]); ages=np.concatenate([L.lo,L.hi]); ages=ages[np.isfinite(ages)&(ages>0)]; mid=np.median(ages) if len(ages) else 1.
    p=(p-f0)/(1-f0) if (L.lfp and L.zi and f0<1) else p
    S=[]; at=None
    if params is not None: v0=inv(params,p,f0); at=-f(v0); S=[v0,v0+rng.normal(0,.3,len(v0))]
    for _ in range(starts*8):
        v=rng.normal(0,2,len(ty)); 
        if fam=='NB' and not L.fixed: v[0]=rng.uniform(-5,8); v[1]=np.log(mid)+rng.normal(0,1)
        elif fam=='BG' and not L.fixed: v[0]=rng.uniform(-5,9); v[1]=-np.log(mid)+rng.normal(0,1.5)
        elif fam=='H': v=-np.log(mid)+rng.normal(0,1)+np.array([0,rng.uniform(0,9)])
        elif law in('Weibull','LogLogistic'): v[0]=np.log(mid)+rng.normal(0,.7)
        elif law=='LogNormal': v[0]=np.log(mid)+rng.normal(0,.7)
        elif law=='BirnbaumSaunders': v[1-bs]=np.log(mid)+rng.normal(0,.7); 
        elif law in('Exponential',): v[0]=-np.log(mid)+rng.normal(0,1.5)
        elif law=='Rayleigh': v[0]=np.log(mid)+rng.normal(0,1.5)
        elif law=='Gamma': v[1]=v[0]-np.log(mid)+rng.normal(0,.5)
        S.append(v)
    vals=np.array([f(v) for v in S]); keep=list(range(2 if params is not None else 0))+[i for i in np.argsort(vals) if i>=2 or params is None][:6]
    best=(np.inf,None)
    for i in keep:
        v=S[i]
        for _ in range(2):
            q=minimize(f,v,method='Nelder-Mead',options=dict(xatol=1e-9,fatol=1e-11,maxiter=600)); v=q.x
        if q.fun<best[0]: best=(q.fun,v)
    return -best[0],nat(best[1]),at,L.scale,best[1],f
