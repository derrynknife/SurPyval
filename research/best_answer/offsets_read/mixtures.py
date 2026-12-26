# Mixtures of a one-parameter family: each bound of D by itself against 40 digits, and "verified" against other mixtures and the ends
import numpy as np,mpmath as mp,surpyval as sp,time,sys,warnings
from surpyval.univariate.parametric import _mixture_proof as M
warnings.simplefilter('ignore'); np.seterr(all='ignore'); mp.mp.dps=40; T0=time.time(); b=int(sys.argv[1]); s=b; res={}; cnt={}; worst=[-9,None]; ends=[0,0]
FAM=dict(Exponential=sp.Exponential,Rayleigh=sp.Rayleigh,Geometric=sp.Geometric,Poisson=sp.Poisson)
def note(k,room,info):
    r=res.setdefault(k,[0,0,np.inf,None]); r[0]+=1; r[1]+=room<0
    if room<r[2]: r[2:]=[float(room),info]
def lik(fam,x,c,lo,hi,r): # each row's likelihood at the rate r (from the definition)
    E=lambda t:mp.exp(-r*t)
    if fam=='Poisson': return mp.exp(-r)*r**int(x)/mp.factorial(int(x))
    if fam=='Geometric':
        return {0:lambda:E(x-1)-E(x),1:lambda:E(x),-1:lambda:1-E(x),2:lambda:E(lo)-E(hi)}[c]()
    q=(lambda v:v) if fam=='Exponential' else (lambda v:mp.mpf(float(v))**2)
    return {0:lambda:r*E(q(x))*(1 if fam=='Exponential' else 2*mp.mpf(float(x))),1:lambda:E(q(x)),-1:lambda:1-E(q(x)),2:lambda:E(q(lo))-E(q(hi))}[c]()
while time.time()-T0<50:
    s+=1; rng=np.random.default_rng([991,s]); fam=list(FAM)[s%4]; N=int(rng.choice([4,8,16])); pr=rng.choice([1.,10.,60.],N)
    x=rng.exponential(pr)+.01; x=np.ceil(x) if fam=='Geometric' else rng.poisson(pr).astype(float) if fam=='Poisson' else x; c=np.zeros(N,int) if fam=='Poisson' else rng.choice([0,0,0,1,-1,2],N); lo=x.copy(); hi=np.where(c==2,x+np.ceil(rng.exponential(5,N)),x); n=rng.integers(1,8,N)
    try: D=sp.SurpyvalData(np.column_stack([lo,hi]) if np.any(c==2) else x,c,n)
    except Exception as e: cnt[str(e)[:50]]=cnt.get(str(e)[:50],0)+1; continue
    R=M._rows_of(FAM[fam],D)
    if R is None: continue
    m=int(rng.integers(1,4)); w=rng.dirichlet(np.ones(m)); u=np.log(1/rng.choice([1.,10.,60.],m)*np.exp(rng.normal(0,.5,m))) if fam!='Poisson' else np.log(rng.choice([1.,10.,60.],m)*np.exp(rng.normal(0,.3,m)))
    if fam=='Rayleigh': u=2*u
    P=np.asarray(R.to(u),float); T=M._terms_of(R,w,P); rr=[-mp.log(1-mp.mpf(float(p))) if fam=='Geometric' else 1/(2*mp.mpf(float(p))**2) if fam=='Rayleigh' else mp.mpf(float(p)) for p in P]
    W=[mp.mpf(float(v)) for v in w]; W=[v/sum(W) for v in W]; rows=[(xx,int(cc),l,h,int(k)) for xx,cc,l,h,k in zip(x,c,lo,hi,n)]
    Mi=[sum(v*lik(fam,xx,cc,l,h,r) for v,r in zip(W,rr)) for xx,cc,l,h,k in rows]; Df=lambda r:sum(k*lik(fam,xx,cc,l,h,r)/q for (xx,cc,l,h,k),q in zip(rows,Mi))-int(sum(n))
    for _ in range(2):
        a=float(rng.uniform(u.min()-3,u.max()+3)); h=10.**rng.uniform(-2.5,0); v,sl=T.at(np.array([a])); B=float(T.bend(np.array([a]),np.array([a+h]))[0])
        d=Df(mp.exp(mp.mpf(a))); note(fam+' value',min(d-mp.mpf(float(v.lo[0])),mp.mpf(float(v.hi[0]))-d),(s,a)); g=mp.diff(lambda t:Df(mp.exp(t)),mp.mpf(a)); note(fam+' slope',min(g-mp.mpf(float(sl.lo[0])),mp.mpf(float(sl.hi[0]))-g)+mp.mpf(10)**-14*(1+abs(g)),(s,a))
        z=mp.mpf(a)+mp.mpf(rng.random())*mp.mpf(h); q=mp.diff(lambda t:Df(mp.exp(t)),z,2); note(fam+' second derivative',mp.mpf(B)-q+mp.mpf(10)**-9*(1+abs(q)),(s,a,h))
    for up in (False,True):
        e=float(u.max()+rng.uniform(0,4)) if up else float(u.min()-rng.uniform(0,6)); q=T.beyond(e,up)
        if np.isfinite(q):
            for z in (0,.3,2,10,60): note(fam+' beyond the last cell',mp.mpf(q)-Df(mp.exp(mp.mpf(e)+(z if up else -z))),(s,e,up))
    # what is called the most likely
    f=M.prove_mixture(FAM[fam],D,np.full(2,.5),np.asarray(R.to(np.array([np.quantile(u,.0)-.7,u.max()+.7])),float))
    cnt[fam,'proven' if f else 'no proof']=cnt.get((fam,'proven' if f else 'no proof'),0)+1
    if f:
        g=np.linspace(-14,9,1200); ug=np.log(np.exp(np.asarray(R.back(f.params)))) ; L=np.vstack([np.exp(R.log_parts(g)),(~np.isfinite(R.until)&(R.k==0)).astype(float),(np.isfinite(R.until)&(R.x==0)).astype(float)]); base=float(np.log(f.w@np.exp(R.log_parts(ug)))@R.n)
        ww=np.full(len(L),1/len(L))
        for _ in range(1500): G=ww@L; ww=ww*((L*(R.n/G)).sum(1)/R.n.sum())
        gain=float(np.log(ww@L)@R.n)-base
        if gain>worst[0]: worst=[gain,(s,fam)]
for k in sorted(res): print(k,'tried %d broken %d least room %.2e %s'%tuple(res[k]))
print(cnt,'| most that a mixture of 1,202 members and ends is above a proven one',worst)
