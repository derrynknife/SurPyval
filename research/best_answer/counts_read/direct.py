import sys,time,warnings,collections,importlib,numpy as np
import surpyval as sp
from gen import make,rows_to_data
from ref import search
warnings.simplefilter('ignore'); np.seterr(all='ignore')
fam,a,lim=sys.argv[1],int(sys.argv[2]),float(sys.argv[3])
mod=importlib.import_module('surpyval.univariate.parametric.'+{'NB':'_negative_binomial_maximum','BG':'_beta_geometric_maximum','H':'_hypoexponential_maximum'}[fam])
C=collections.Counter(); T=time.time(); s=a; rng=np.random.default_rng([55,a]); slow=0
while time.time()-T<lim:
    d=make(fam,s); s+=1
    d['opt']={k:v for k,v in d['opt'].items() if k=='stages'}   # plain fits only
    if (np.asarray(d['xr'])==0).any():
        k=np.asarray(d['xr'])>0
        for q in ('xl','xr','c','n','w','tl'):
            if d.get(q) is not None: d[q]=np.asarray(d[q])[k]
    try: data=rows_to_data(sp,d)
    except Exception as e: C['data '+type(e).__name__]+=1; continue
    best,nat,at,sc_,v,f=search(fam,d,starts=6,seed=s)
    N=float(np.sum(d['n'])); tol=1e-9*max(1,abs(best))+1e-10*N
    if tol>2e-7: C['too large to judge']+=1; big=True
    else: big=False
    t=time.time(); g=mod.shortfall(data,nat); slow=max(slow,time.time()-t)
    ext=max(np.abs(np.log(np.abs(nat[:2]))))
    far=(fam=='NB' and nat[0]>1e6) or (fam=='BG' and sum(nat)>1e6) or (fam=='H' and max(nat)/min(nat)>1e6) or not np.isfinite(best) or best>-1e-9
    if g is None:
        C['none at a limit' if far else 'none, interior'+(' big' if big else '')]+=1
        if not far and not big: print('NOPROOF',s-1,nat,best,'n',N,'c',np.unique(d['c']),'tl',d.get('tl') is not None)
    else:
        C['proven'+(' FAR' if far else '')]+=1
        if far: print('PROVEN FAR',s-1,nat,best,g)
        # a second search, from the proven point
    # off the top
    if np.isfinite(best):
        for goal in (3e-6,1e-5,1e-3,1e-1,1.):
            u=rng.normal(size=len(v)); lo,hi=0,1e-9
            while best+f(v+hi*u)<goal and hi<1e6: hi*=3
            for _ in range(50):
                m=.5*(lo+hi); lo,hi=(m,hi) if best+f(v+m*u)<goal else (lo,m)
            w=v+hi*u; short=best+f(w)
            if not (goal*.9<short<goal*3): C['off skipped']+=1; continue
            # natural parameters of w
            if fam=='NB': r,m=np.exp(w); P=[r,r/(r+m)]
            elif fam=='BG':
                S=np.exp(w[0]); P=[S/(1+np.exp(-w[1])),S/(1+np.exp(w[1]))]
            else: P=list(np.exp(w))
            g2=mod.shortfall(data,P); C['off tried']+=1
            if g2 is not None and short>1.05e-6+tol: C['FALSE']+=1; print('FALSE',fam,s-1,goal,short,g2,P,nat,best,'tol',tol)
print(fam,a,s-a,'slowest proof %.2f'%slow,dict(C))
