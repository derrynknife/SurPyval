"""_curve_ceiling.py: each bound (strip, small end, large end) against my own ridge; the three small inequalities that
the code uses beside Lean's. Seeds 98000 + s, fixed before the first run."""
import numpy as np,warnings,mpmath as mp; warnings.simplefilter('ignore'); np.seterr(all='ignore')
src=open('right_truncation.py').read(); exec(src.split("T=collections.Counter()")[0].replace('97000','98000'))
from surpyval.univariate.parametric.fitters import _curve_ceiling as cc, _one_curve as oc
from surpyval.utils.surpyval_data import SurpyvalData
import surpyval as sp
low={};cnt={};gap={}
def note(k,U,top):
    if not np.isfinite(U): cnt[k+' none']=cnt.get(k+' none',0)+1; return
    cnt[k]=cnt.get(k,0)+1; low[k]=low.get(k,0)+(U<top-1e-7*(1+abs(top))); gap.setdefault(k,[]).append(U-top)
for s in range(150):
    R=sample(s,1)[0]
    if s%3==0: R=[w if w[0]!=0 else (2,w[1],w[1]+2.,w[3],w[4]+2. if w[4]<INF else INF,w[5]) for w in R]
    X=[];c=[];n=[];tl=[];tr=[]
    for q,a,e,l,r,m in R:
        X.append([a,e] if q==2 else [e,e] if q==-1 else [a,a]);c.append(q);n.append(m);tl.append(l);tr.append(r)
    try: curve=oc.curve_of(sp.Weibull,SurpyvalData(x=X,c=c,n=n,tl=tl,tr=tr))
    except Exception as ex:
        if s<2: print(type(ex),ex)
        continue
    if curve is None: continue
    side=cc.side_of(curve); D=-sum(w[5]*np.log(w[1]) for w in R if w[0]==0)
    p=lambda b: best(R,b/curve.wide)+D
    r=np.random.default_rng(98000+s)
    for _ in range(4):
        b=float(np.exp(r.uniform(np.log(.1),np.log(15))));w=float(np.exp(r.uniform(-5,-.7)))
        U=cc.over_strips(side,np.array([b]),np.array([b*(1+w)]))[0]; note('strip',U,max(p(t) for t in np.linspace(b,b*(1+w),5)))
    for v in(.01,.05,.3): note('small',cc._below(side,v),max(p(t) for t in v*np.array([1,.7,.3,.1,.01])))
    for B in(5.,15.,40.): note('large',cc._above(side,B),max(p(t) for t in B*np.array([1,1.2,2,4])))
print(cnt,'too low',low,{k:round(float(np.median(v)),4) for k,v in gap.items()})
mp.mp.dps=40
chi=lambda v:1-(v/2/mp.sinh(v/2))**2
print('chi lower series holds',all(chi(mp.mpf(v))>=mp.mpf(v)**2/12-mp.mpf(v)**4/240 for v in np.linspace(.001,.1,200)))
