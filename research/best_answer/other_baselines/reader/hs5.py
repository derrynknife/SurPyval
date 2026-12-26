import sys; A0,A1=sys.argv[1:3]
import sys; sys.argv=["x","/dev/null"]; exec(open("../wt/lim.py").read().split("for seed in")[0])
from collections import Counter; import surpyval.univariate.regression._fit_skeleton as F
fired=[]; o=F.best_within
def spy(*a,**k):
    w=o(*a,**k); fired.append(w is not None and not w.on); return w
F.best_within=spy; C=Counter()
def excess(Z,*params): return 1.0/(1.0+anp.exp(anp.dot(Z,anp.array(params))))
for seed in range(int(A0),int(A1)):
    r=np.random.default_rng([seed,97]); N=int(r.integers(6,20)); D=("Weibull","Exponential","LogNormal","Gumbel")[seed%4]; phi=(LogLinearPhi.phi,ratio,excess)[int(r.integers(0,3))]
    q=1; z=(np.arange(N)%(q+1)); Z=np.stack([(z==j+1)*1. for j in range(q)],1); x=np.round(10*r.weibull(1.5,N),2)+.1; c=(r.random(N)<.2)*1; c[z==1]=1; c[0]=0
    if q>1: c[2]=0
    n=np.round(10**r.uniform(6,9.5,N)).astype(np.int64); size=10.**r.integers(-2,3); lim=10.**r.uniform(1.3,9)*size; fired.clear()
    a=fit(getattr(sp,D),phi,lim,x,Z/size,c,n,float(r.choice([.1,-3,-12,-18,-25]))*size); C[(a[0],"within says peak" if any(fired) else "")]+=1
    if a[0] in("not proven","verified","local maximum") and not any("bound you gave" in m for m in a[3]): print("PEAK SAID",seed,D,phi.__name__,"lim/size",lim/size,size,a[:3],a[3])
print(C)
