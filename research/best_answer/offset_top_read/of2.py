# the top found by _top against the root of the same slope in 60 digits, on random Gamma samples with an offset. seeds first
import sys,numpy as np,mpmath as mp,surpyval as sp,warnings; warnings.simplefilter("ignore"); mp.mp.dps=50
from surpyval.univariate.parametric.fitters import offset_formula as F
R=[]
for s in range(1200):
    r=np.random.default_rng([119,s]); n=int(r.integers(3,30)); k=s%4
    x=1+(r.gamma([.4,1.2,5,300][k],1,n)); x=np.r_[1+1e-9*r.random(),x] if k==0 and s%8==0 else x
    d=sp.SurpyvalData(np.sort(x)); seen=F._sighted(sp.Gamma,d)
    if seen is None or not seen[-1]: continue
    f=F._Slope(seen[0],True); g=[mp.mpf(float(v)) for v in f.ages.g.mid]; sh=[mp.mpf(float(v)) for v in f.ages.share.mid]; D=[v-1 for v in g]
    D=[mp.mpf(float(v)) for v in f.ages.d.mid]
    def slope(q):
        w=[1+q*v if abs(v+1)>1e-3 else (1-q)+q*gg for v,gg in zip(D,g)]; C=sum(a*v*v/b for a,v,b in zip(sh,D,w)); B=C/(1+q*q*C); K=1/(q*q*B); gap=K*(mp.log(K)-mp.digamma(K)); return sum(a*v*v*(q*v-mp.log(b))/(q*v)**2 for a,v,b in zip(sh,D,w) if v)-gap*B
    for t in seen[-1]:
        got=F._top(f,*t)
        try: root=mp.findroot(slope,(mp.mpf(got)*(1-mp.mpf(10)**-6),mp.mpf(got)*(1+mp.mpf(10)**-6)),solver="secant",tol=1e-60)
        except Exception as e: continue
        err=min(abs(got/root-1),abs((1-got)/(1-root)-1) if 0 else abs(got/root-1)); near=abs((1-mp.mpf(got))/(1-root)-1); R.append((s,k,n,float(got),float(err),float(near)))
R=np.array(R); print(len(R),"tops; greatest relative error of s %.1e, of 1-s %.1e; median %.1e"%(R[:,4].max(),R[:,5].max(),np.median(R[:,4]))); i=np.argsort(-R[:,4])[:4]; print(R[i]); print(R[np.argsort(-R[:,5])[:4]])
