import sys,time,warnings,collections,numpy as np,surpyval as sp
from scipy import special as sc
from scipy.optimize import minimize
from surpyval.utils.no_maximum import NoFiniteMaximumError
from ref import search
fam=sys.argv[1]; F=fam; k=2
exec(open('ptcore.py').read())
np.seterr(all='ignore'); C=collections.Counter(); T=time.time(); s=0; ex=[]
while time.time()-T<50:
    rng=np.random.default_rng([12021,s]); s+=1
    nf=int(rng.integers(1,3)); nr=int(rng.integers(1,4)); t=np.sort(np.exp(rng.normal(2,1,nf+nr))); 
    x=t.copy(); c=np.ones(nf+nr,int); c[rng.choice(nf+nr-1,nf,replace=False) if nf+nr-1>=nf else [0]]=0
    n=rng.integers(1,20,nf+nr); opt={}
    if fam in('NB','BG','D'): x=np.maximum(1,np.round(x))
    if fam=='H3': opt={'stages':3}
    if fam=='D': D=sp.Discretize(sp.Weibull)
    else: D={'NB':sp.NegativeBinomial,'BG':sp.BetaGeometric,'H2':sp.Hypoexponential,'H3':sp.Hypoexponential}.get(fam) or sp.PromotionTime(getattr(sp,fam))
    if fam=='H2': opt={'stages':2}
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter('always')
        try: m=D.fit(x,c,n,**opt)
        except NoFiniteMaximumError as e: C['refused']+=1; continue
        except Exception as e: C['ERR '+str(e)[:60]]+=1; continue
    at=-m.neg_ll(); best=None
    if fam in('NB','BG','H2','D'):
        d=dict(xl=x,xr=x,c=c,n=n,opt={},fam='Weibull'); f2={'H2':'H'}.get(fam,fam); best=search(f2,d,params=np.array(m.params) if np.isfinite(at) else None,starts=6)[0]
    elif fam!='H3':
        L=[]
        f=lambda v:-prof(v,x,c,n,np.zeros(len(x)))[0]; med=np.median(x[c==0]); r=np.random.default_rng(1); G=[]
        for _ in range(80):
            a=np.log(med)+r.normal(0,1.5); q=r.normal(.5,1.5)
            G.append(np.array([q,q-a]) if F=='Gamma' else np.array([a,a+r.normal(1,2)]) if F=='InverseGaussian' else np.array([a,r.normal(0,1.5)]))
        G.sort(key=f); best=max(-minimize(f,minimize(f,g,method='Nelder-Mead').x,method='Nelder-Mead',options=dict(xatol=1e-9,fatol=1e-11,maxiter=800)).fun for g in G[:4])
    short=None if best is None else best-at
    key=(m.maximum,m.maximum_exists,'warned' if W else 'SILENT', '' if short is None else 'short>1e-3' if not short<1e-3 else 'short>1e-6' if short>1.1e-6 else 'at top'); C[key]+=1
    if m.maximum!='no finite maximum' and short is not None and not short<1e-3 and len(ex)<4: ex.append((x.round(3).tolist(),c.tolist(),n.tolist(),m.params.tolist(),at,best,m.maximum,m.maximum_exists,[str(w.message)[:150] for w in W]))
print(fam,s,dict(C)); [print('   ',e) for e in ex[:3]]
