"""Data made to make the steps many, and the outcome."""
import numpy as np,surpyval as sp,warnings,collections; warnings.simplefilter("ignore")
import surpyval.univariate.parametric.fitters.direct_moments_and_spacings as d
r=np.random.default_rng([9951,1]); L=("Weibull","LogNormal","LogLogistic","Normal","Logistic","Gumbel","GumbelLEV"); mx=collections.defaultdict(lambda:(0,)); no=collections.Counter(); tot=0
for i in range(6000):
    law=L[i%7]; n=int(r.choice([1,2,3,5,12,60])); k=i//7%8
    x=[r.normal(size=n),np.r_[r.normal(size=max(n-1,0)),1e6],np.r_[r.normal(size=max(n-1,0))*1e-6,1.],r.standard_cauchy(n)*10**r.uniform(-3,3),np.round(r.normal(size=n)*2),np.exp(r.normal(size=n)*20),np.r_[0,2.**np.arange(n-1)*1.],-np.exp(r.normal(size=n)*8)][k]
    m=int(r.choice([0,1,4])); y=np.r_[x,r.choice([-1e5,-3,0,2,50,1e5],m)*1.]; c=np.r_[np.zeros(len(x)),r.choice([-1,1],m)].astype(int); cnt=np.where(r.random(len(y))<.2,10**r.integers(1,7),1)
    if law in L[:3]: y=np.exp(np.clip(y/ (np.max(np.abs(y))/r.choice([1,50,600]) if np.max(np.abs(y))>0 else 1),-600,600))
    if not np.all(np.isfinite(y)): continue
    f=d.solve_spacings(getattr(sp,law),y,c,cnt); tot+=1
    if f is None: no[law,k]+=1; continue
    if f.evaluations>mx[law][0]: mx[law]=(f.evaluations,k,n,f.gap)
print(tot,"solved",tot-sum(no.values())); [print(l,v) for l,v in mx.items()]; print("left to the search",dict(collections.Counter({k:sum(v for (l,q),v in no.items() if q==k) for k in range(8)})))
