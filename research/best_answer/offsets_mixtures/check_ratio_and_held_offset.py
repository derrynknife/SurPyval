# hr and held offsets: package "verified" vs an independent search with scipy laws
import sys, numpy as np, warnings, surpyval as s, time
from scipy.optimize import minimize
from scipy import stats
seed=int(sys.argv[1]); rng=np.random.default_rng(seed)
def law(f,p):
    a,b=p
    return {'Weibull':lambda:stats.weibull_min(b,scale=a),'LogNormal':lambda:stats.lognorm(b,scale=np.exp(a)),'LogLogistic':lambda:stats.fisk(b,scale=a),
     'Normal':lambda:stats.norm(a,b),'Logistic':lambda:stats.logistic(a,b),'Gumbel':lambda:stats.gumbel_l(a,b),'GumbelLEV':lambda:stats.gumbel_r(a,b),
     'BirnbaumSaunders':lambda:stats.fatiguelife(a,scale=b),'InverseGaussian':lambda:stats.invgauss(a/b,scale=b),'Gamma':lambda:stats.gamma(a,scale=1/b)}[f]()
def ll(f,p,rows,tl,g,h):
    a,b=rows.T; ex=a==b
    with np.errstate(all='ignore'):
        d=law(f,p); Sa=h*d.logsf(a-g); Sb=h*d.logsf(b-g)
        e=np.log(h)+d.logpdf(a-g)+(h-1)*d.logsf(a-g)
        out=np.where(ex,e,np.where(np.isinf(b),Sa,Sa+np.log(-np.expm1(np.minimum(Sb-Sa,0)))))
        v=np.sum(out-h*d.logsf(tl-g))
    return v if np.isfinite(v) else -np.inf
stat={};bad=0;t0=time.time()
while time.time()-t0<40:
    f=str(rng.choice(['Weibull','LogNormal','LogLogistic','Normal','Logistic','Gumbel','GumbelLEV','BirnbaumSaunders','InverseGaussian','Gamma']))
    kind=str(rng.choice(['ex','er','any','late'])); mode=str(rng.choice(['hr','gamma'])) if f not in('Normal','Logistic','Gumbel','GumbelLEV') else 'hr'
    n=rng.integers(4,14); x=rng.weibull(rng.choice([1.,3]),n)*10+1; g=0.; h=1.
    if mode=='hr': h=float(rng.choice([.2,.6,1.7,6]))
    else: g=float(rng.choice([-5,.9,2])); x=x+1.5
    rows=[]
    for v in x:
        r=rng.random()
        rows.append((v,v) if kind=='ex' or r<.6 else (v,np.inf) if kind!='any' or r<.75 else (-np.inf if mode=='hr' and f in('Normal','Logistic','Gumbel','GumbelLEV') else -np.inf,v) if r<.88 else (v,v+3))
    rows=np.array(rows); tl=np.full(n,-np.inf)
    if kind=='late': tl=np.where(rng.random(n)<.5,x*rng.random(n),-np.inf)
    kw={'hr':h} if mode=='hr' else dict(offset=True,fixed={'gamma':g})
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore'); m=getattr(s,f).fit(xl=rows[:,0],xr=rows[:,1],tl=tl if kind=='late' else None,**kw)
    except Exception as e: key=(f,mode,kind,type(e).__name__); stat[key]=stat.get(key,0)+1; continue
    key=(f,mode,kind,m.maximum); stat[key]=stat.get(key,0)+1
    if m.maximum!='verified': continue
    L0=ll(f,m.params,rows,tl,g,h)
    if abs(L0+m._neg_ll)>1e-6: print('ll',key,L0,m._neg_ll,g,h); bad+=1
    pos=[f not in('LogNormal','Normal','Logistic','Gumbel','GumbelLEV'),True]
    P=lambda u:[np.exp(u[i]) if pos[i] else u[i] for i in (0,1)]
    u0=np.array([np.log(m.params[i]) if pos[i] else m.params[i] for i in (0,1)]); best=-np.inf
    for k in range(3):
        r=minimize(lambda u:-ll(f,P(u),rows,tl,g,h),u0+rng.normal(0,1,2)*(1 if pos[0] else m.params[1]),method='Nelder-Mead',options=dict(xatol=1e-6,fatol=1e-9,maxiter=300)); best=max(best,-r.fun)
    if best>L0+m.maximum_gap+2e-9: print('BEATEN',key,best-L0,m.params,g,h,rows.tolist()); bad+=1
agg={}
for (f,mode,kind,w),k in stat.items(): agg.setdefault((mode,kind,f),{})[w]=k
for k in sorted(agg): print(*k,agg[k])
print('bad',bad)
