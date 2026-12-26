# Theorem 16's numbers in use: the peak in 40 digits against the fit's distance and height; K by itself against third derivatives at points inside the ball
import sys,time,warnings,numpy as np,mpmath as mp,surpyval as sp
from surpyval.univariate.parametric import _mixture_peak as P
warnings.simplefilter("ignore"); np.seterr(all="ignore"); mp.mp.dps=40; rng=np.random.default_rng([16,int(sys.argv[1])]); t0=time.time(); n=no=0; wd=wh=0.; bad=0
F=[sp.Weibull,sp.LogNormal,sp.LogLogistic,sp.Normal,sp.Logistic,sp.Gumbel,sp.GumbelLEV]
def L(rows,t,m):
    e,a,b=t[:m],t[m:2*m],t[2*m:]; s=mp.fsum(mp.exp(q) for q in e); tot=mp.mpf(0)
    for y,k,w in zip(rows.y,rows.kind,rows.n):
        y=mp.mpf(float(y)); q=mp.mpf(0)
        for i in range(m):
            z=a[i]+b[i]*y
            if rows.law=="normal": g,G,S=mp.npdf(z),mp.ncdf(z),mp.ncdf(-z)
            elif rows.law=="logistic": G=1/(1+mp.exp(-z));S=1/(1+mp.exp(z));g=G*S
            elif rows.law=="smallest": S=mp.exp(-mp.exp(z));G=-mp.expm1(-mp.exp(z));g=mp.exp(z)*S
            else: G=mp.exp(-mp.exp(-z));S=-mp.expm1(-mp.exp(-z));g=mp.exp(-z)*G
            q+=mp.exp(e[i])/s*(b[i]*g if k==0 else S if k==1 else G)
        tot+=float(w)*mp.log(q)
    return tot
i=0
while time.time()-t0<50:
    d=F[i%7]; i+=1; N=int(rng.integers(14,30)); x=np.r_[rng.normal(10,1,N//2),rng.normal(22,2,N-N//2)].round(1); c=rng.choice([0,0,0,0,1,-1],N)
    try: m=sp.MixtureModel.fit(x,c=c,dist=d,m=2)
    except Exception: continue
    k=P.peak_beside(d,m.data,m.w,m.params)
    if k is None: no+=1; continue
    rows=P._rows_of(d,m.data); pl=np.array([rows.to(*map(float,p)) for p in k.params]); t=[mp.mpf(float(v)) for v in np.r_[np.log(k.w),pl[:,0],pl[:,1]]]; H=P._at(rows,np.array([float(v) for v in t]),2)[-1]
    # Newton in 40 digits with numerical slopes, the information of the fit held (a contraction beside it)
    Hi=np.linalg.inv(H); f=lambda v:L(rows,[t[0]]+list(v),2); v=t[1:]; h=mp.mpf(10)**-12
    for _ in range(9):
        g=[(f([q+(h if a==j else 0) for a,q in enumerate(v)])-f([q-(h if a==j else 0) for a,q in enumerate(v)]))/(2*h) for j in range(5)]
        st=[mp.fsum(mp.mpf(float(Hi[a,j]))*g[j] for j in range(5)) for a in range(5)]; v=[q+s for q,s in zip(v,st)]
        if max(abs(s) for s in st)<mp.mpf(10)**-20: break
    o=np.array([float(a-b) for a,b in zip(v,t[1:])]); dist=float(np.sqrt(o@H@o)); rise=float(f(v)-f(t[1:])); n+=1; bad+=dist>k.within or rise>k.short_by; wd=max(wd,dist/k.within); wh=max(wh,rise/k.short_by)
print(sys.argv[1],"peaks",n,"none shown",no,"outside what is said",bad,"most of the distance",wd,"of the height",wh)
