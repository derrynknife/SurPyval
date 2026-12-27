"""offset_formula beside 40 digits: J's sign, the top, the height, the ceiling, the peak in sight. python of1.py SEED SETS"""
import sys,numpy as np,mpmath as mp,surpyval as sp,time
from collections import Counter
import surpyval.univariate.parametric.fitters.offset_formula as F
mp.mp.dps=50; rng=np.random.default_rng([5,int(sys.argv[1])]);C=Counter()
def prof(x,n,gam,g):
    """profile log-likelihood at offset g, by definition; and best parameters"""
    w=[mp.mpf(float(v))-g for v in x]; N=sum(n); m=mp.fsum(a*b for a,b in zip(n,w))/N; L=mp.fsum(a*mp.log(b) for a,b in zip(n,w))/N
    if gam:
        D=mp.log(m)-L; k=mp.findroot(lambda q:mp.log(mp.e**q)-mp.digamma(mp.e**q)-D,mp.log((3-D+mp.sqrt((D-3)**2+24*D))/(12*D))); k=mp.e**k
        return N*(k*mp.log(k/m)-mp.loggamma(k)+(k-1)*L-k),(k,k/m)
    h=mp.fsum(a/b for a,b in zip(n,w))/N; lam=1/(h-1/m)
    return N*(mp.log(lam)/2-mp.log(2*mp.pi)/2-1.5*L-mp.mpf(1)/2),(m,lam)
worst=0;tw=0;ts=[0,0]
for i in range(int(sys.argv[2])):
    m=int(rng.integers(3,14)); kind=i%4
    x=np.round({0:rng.weibull(1.5,m)*30+20,1:rng.normal(50,5,m),2:np.exp(rng.normal(2,1,m)),3:rng.uniform(0,1,m)**3*100}[kind],[1,2,3,0][kind])
    if i%5==0: x=x*10.**rng.integers(-8,9)
    n=rng.integers(1,6,m) if i%3==0 else np.ones(m,int)
    if len(np.unique(x))<3: continue
    x_=x-x.min()+ (x.max()-x.min())*.5 if x.min()<=0 else x
    d=sp.SurpyvalData(x_,n=n); x,n=d.x,[int(v) for v in d.n]
    for gam,law in((True,sp.Gamma),(False,sp.InverseGaussian)):
        t=time.time(); f=F.formula_peak(law,d); ts[1]+=time.time()-t; t=time.time(); s=F.peak_in_sight(law,d); ts[0]+=time.time()-t
        C[law.name,"formula",None if f is None else (f.peaks,f.highest),"sight",s is not None]+=1
        if f is not None and f.peaks==0 and s is not None: print("CONTRADICTION",i,x.tolist())
        for tag,g,par in ([] if s is None else [("sight",*s)])+([] if f is None or f.gamma is None or not np.isfinite(f.gamma) or f.params is None else [("formula",f.gamma,f.params)]):
            if not np.isfinite(g): C[tag,"g inf"]+=1; continue
            span=mp.mpf(float(x.min()))-mp.mpf(float(g))
            v,p=prof(x,n,gam,mp.mpf(float(g))); ok=True
            for h in ("1e-3","1e-2"):
                lo,hi=[prof(x,n,gam,mp.mpf(float(g))+z*mp.mpf(h)*span)[0] for z in(-1,1)]
                if not(v>=lo and v>=hi): ok=False
            C[law.name,tag,"a peak" if ok else "NOT A PEAK"]+=1
            if not ok: print("NOTPEAK",law.name,tag,i,g,x.tolist(),n,[float(q-v) for q in(lo,hi)])
            e=max(abs(float(a)/float(b)-1) for a,b in zip(par,p)); worst=max(worst,e)
            if tag=="formula" and f.ceiling is not None:
                # true top
                a,b=float(-2),float(2)
                q=lambda z:-prof(x,n,gam,mp.mpf(float(x.min()))-span*mp.e**z)[0]
                lo_,hi_=mp.mpf("-.05"),mp.mpf(".05")
                for _ in range(60):
                    c1,c2=lo_+(hi_-lo_)*mp.mpf("0.382"),lo_+(hi_-lo_)*mp.mpf("0.618")
                    if q(c1)<q(c2): hi_=c2
                    else: lo_=c1
                top=-q((lo_+hi_)/2); C["ceiling",law.name,"above the top" if mp.mpf(f.ceiling)>=top else "BELOW"]+=1; tw=max(tw,float(f.ceiling-top))
                if mp.mpf(f.ceiling)<top: print("BELOW",i,law.name,float(f.ceiling-top),x.tolist(),n)
print("worst parameter",worst,"ceiling over top at most",tw,"seconds sight, formula",ts)
for q in sorted(C.items(),key=str): print(q)
