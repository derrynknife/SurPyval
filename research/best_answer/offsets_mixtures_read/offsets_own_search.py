"""Offsets: Exponential, Rayleigh, Gompertz, against an own search."""
import sys,warnings,time
import numpy as np
from scipy.optimize import minimize
import surpyval as sp
from surpyval.univariate.parametric.fitters.offset_proof import prove_offset
from surpyval.utils.no_maximum import NoFiniteMaximumError
sys.path.insert(0,__import__('os').path.dirname(__file__))
from own import ll
warnings.simplefilter('ignore')
fam,seed,T=sys.argv[1],int(sys.argv[2]),float(sys.argv[3])
rng=np.random.default_rng(seed)
def sample():
    m=int(rng.choice([1,2,3,4,6,9,14,30],p=[.05,.1,.15,.2,.2,.15,.1,.05]))
    x=rng.weibull(rng.choice([.5,.8,1.5,3.,8.]),m)*10+rng.choice([0,4,-7,1000])
    st=rng.random()
    if st<.35: x=np.round(x)
    elif st<.45: x=np.round(x/4)*4
    elif st<.5: x[:]=x[0]+rng.random(m)*1e-6
    lo,hi=x.copy(),x.copy(); e=np.full(m,-np.inf); r=np.full(m,np.inf)
    k=rng.choice(['complete','running','any','late','win','intervals'])
    u=rng.random(m)
    if k in('running','late','win'): hi[u>.6]=np.inf
    if k in('any','win'):
        hi[(u>.5)&(u<.65)]=np.inf; s=(u>=.65)&(u<.8); lo[s]=-np.inf; hi[u>=.8]+=rng.choice([1.,3.,20.])
    if k=='intervals': hi=hi+rng.integers(1,6,m)
    if k in('late','win'):
        q=rng.random(m)<.6; e=np.where(q,x-rng.exponential(5,m),e)
        if rng.random()<.5: e=np.floor(e)
        e=np.where(e<np.where(np.isfinite(hi),np.minimum(hi,x),x),e,-np.inf)
        lo=np.where(np.isneginf(lo),lo,lo)
    if k=='win':
        q=rng.random(m)<.4; top=np.where(np.isfinite(hi),hi,x)
        r=np.where(q,top+rng.exponential(5,m)+.1,r)
    n=np.ones(m) if rng.random()<.6 else rng.integers(1,6,m).astype(float)
    if rng.random()<.1: n=n*rng.choice([1e-6,1e4])*rng.random(m)
    return k,lo,hi,e,r,n
def sup(lo,hi,e,r,n,unit,x0):
    """best LL by a zooming profile (2 par) / many starts (Gompertz)"""
    f=np.where(np.isfinite(hi)&((lo==hi)|np.isfinite(hi)),hi,np.inf)
    f=np.where(np.isposinf(hi),np.inf,f); gm=np.min(f)
    if not np.isfinite(gm): return None
    ex=lo==hi
    kn=np.r_[lo,hi,e,r]; kn=kn[np.isfinite(kn)&(kn<=gm)]
    g=np.unique(np.r_[gm-unit*np.geomspace(1e-12,1e6,140),kn,kn-1e-9*unit,kn+1e-9*unit,x0[0]]); g=g[g<=gm]
    if fam=='Gompertz':
        best=-np.inf;arg=None
        for g0 in list(np.quantile(g,[0,.3,.6,.9]))+[gm,x0[0]]:
            for s in range(3):
                z=[rng.normal(0,2)/unit, np.log(1/unit)+rng.normal(0,2)]
                fn=lambda v: -float(ll(fam,lo,hi,e,r,n,min(gm,gm-abs(v[2])*unit),v[0]/unit,np.exp(np.clip(v[1],-600,600))))
                res=minimize(lambda v:min(fn(v),1e300),[z[0]*unit,z[1],(gm-g0)/unit],method='Nelder-Mead',options=dict(maxiter=800,xatol=1e-9,fatol=1e-11))
                if -res.fun>best: best,arg=-res.fun,res.x
        res=minimize(lambda v:min(fn(v),1e300),arg,method='Nelder-Mead',options=dict(maxiter=2000,xatol=1e-10,fatol=1e-12))
        return max(best,-res.fun),(gm-abs(res.x[2])*unit,res.x[0]/unit,np.exp(res.x[1]))
    # rate b (concave for Exponential; Rayleigh b=1/sigma)
    par=(lambda b:b) if fam=='Exponential' else (lambda b:1/b)
    def prof(g):
        L=np.linspace(np.log(1/unit)-25,np.log(1/unit)+30,111)
        v=ll(fam,lo,hi,e,r,n,g[:,None],par(np.exp(L))[None,:]); i=np.argmax(v,1)
        a,c=L[np.maximum(i-1,0)],L[np.minimum(i+1,110)]
        ph=(5**.5-1)/2
        for _ in range(48):
            p,q=c-ph*(c-a),a+ph*(c-a)
            fp=ll(fam,lo,hi,e,r,n,g,par(np.exp(p)));fq=ll(fam,lo,hi,e,r,n,g,par(np.exp(q)))
            l=fp>fq; c=np.where(l,q,c);a=np.where(l,a,p)
        m=(a+c)/2; return np.maximum(ll(fam,lo,hi,e,r,n,g,par(np.exp(m))),v.max(1)),m,i
    best=(-np.inf,None)
    for z in range(5):
        v,m,i=prof(g); o=np.argmax(v)
        if v[o]>best[0]: best=(v[o],(g[o],par(np.exp(m[o])),i[o]))
        tops=np.argsort(v)[::-1][:3]; new=[]
        for t in tops: new.append(np.linspace(g[max(t-1,0)],g[min(t+1,len(g)-1)],25))
        g=np.unique(np.concatenate(new))
    return best
t0=time.time(); c=dict(fit=0,ver=0,refused=0,other=0,pert=0,pertok=0); mx=0; open_={}
while time.time()-t0<T:
    k,lo,hi,e,r,n=sample()
    unit=rng.choice([1.,1.,1.,1e-7,1e8]); lo,hi,e,r=(v*unit for v in(lo,hi,e,r))
    fv=np.r_[lo,hi];fv=fv[np.isfinite(fv)]; U=max(np.ptp(fv),1e-9*np.max(np.abs(fv)),1e-300)
    kw=dict(xl=lo,xr=hi,w=n)
    if np.any(np.isfinite(e)): kw['tl']=e
    if np.any(np.isfinite(r)): kw['tr']=r
    d=getattr(sp,fam); tag=(k,lo.tolist(),hi.tolist(),e.tolist(),r.tolist(),n.tolist())
    c['fit']+=1
    N=n/n.mean()
    try: m=d.fit(offset=True,**kw)
    except NoFiniteMaximumError as x:
        c['refused']+=1; continue
    except Exception as x:
        c['other']+=1; key=str(x)[:60]; open_[key]=open_.get(key,0)+1; continue
    if m.maximum!='verified':
        open_[(k,m.maximum)]=open_.get((k,m.maximum),0)+1; 
        if rng.random()>.3: continue
    p=[float(v) for v in m.params]; at=float(ll(fam,lo,hi,e,r,N,m.gamma,*p))
    s=sup(lo,hi,e,r,N,U,(float(m.gamma),))
    if s is None: continue
    if m.maximum=='verified':
        c['ver']+=1; mx=max(mx,s[0]-at)
        if s[0]-at>1.05e-6+1e-12*N.sum()*20: print('FALSE VERIFIED',s[0]-at,s,m.gamma,p,tag,flush=True)
        if abs(-m._neg_ll-float(ll(fam,lo,hi,e,r,n,m.gamma,*p)))>1e-7*max(1,abs(m._neg_ll)): print('LL differs',m._neg_ll,-float(ll(fam,lo,hi,e,r,n,m.gamma,*p)),tag,flush=True)
    # off the top
    for _ in range(3):
        c['pert']+=1
        g0=m.gamma-abs(rng.normal())*U*10.**rng.uniform(-8,0)*(rng.random()<.8)
        q=np.array(p)*np.exp(rng.normal(size=len(p))*10.**rng.uniform(-6,0))
        with np.errstate(all='ignore'): o=prove_offset(d,m.surv_data,g0,q)
        if o is None: continue
        c['pertok']+=1; a2=float(ll(fam,lo,hi,e,r,N,o[0],*o[1]))
        if s[0]-a2>1.05e-6+1e-12*N.sum()*20: print('FALSE prove_offset',s[0]-a2,s,o,g0,q,tag,flush=True)
print(fam,seed,c,'max short',mx,open_)
