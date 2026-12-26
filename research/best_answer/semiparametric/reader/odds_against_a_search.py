import sys,time,warnings,numpy as np,surpyval as sp
from scipy.optimize import minimize
from surpyval.univariate.regression.proportional_odds import proportional_odds as M
warnings.simplefilter("ignore"); np.seterr(all="ignore"); rng=np.random.default_rng(int(sys.argv[1])); got={}; real=M.shortfall
M.shortfall=lambda l,u,g:(got.update(a=(l,u,g)),real(l,u,g))[1]
bad=tot=beat=nb=0; off=[]; t0=time.time()
while time.time()-t0<45:
    N=int(rng.integers(5,25)); q=int(rng.integers(1,3)); x=rng.integers(1,rng.choice([4,15]),N).astype(float); c=(rng.random(N)<.3).astype(int); Z=rng.normal(size=(N,q)); n=np.where(rng.random(N)<.2,50,1)
    try: m=sp.ProportionalOdds.fit(x,Z,c=c,n=n)
    except ValueError: continue
    if m.maximum!="verified": continue
    l,u,g=got["a"]; T=np.unique(x[c==0]); k=np.searchsorted(T,x,side="right"); f=c==0; z=Z-(Z.mean(0)-l.Zt.mean(0))
    def L(u,g):
        G=np.r_[0,np.cumsum(np.exp(u))]; eta=z@g; w=k>0
        return float(n[f]@(u[k[f]-1]+eta[f])-(n*(1+f))[w]@np.logaddexp(0,np.log(G[k[w]])+eta[w]))
    # the package's log jumps for my centre: the shift is a move of u
    s0=0.; B=L(u,g); off.append(B-m.log_likelihood)
    top=max(-minimize(lambda p:-L(p[:T.size],p[T.size:]),np.r_[u+s0+rng.normal(size=u.size)*h,g*(h<.5)+rng.normal(size=q)*h],method="BFGS",options=dict(gtol=1e-10,maxiter=800)).fun for h in(.1,1.)); nb+=1; beat+=top>m.log_likelihood+m.maximum_gap+1e-11*(1+abs(top))
    for h in(1e-6,1e-5,1e-4,3e-4,1e-3):
        a,b=u+rng.normal(size=u.size)*h,g+rng.normal(size=q)*h; s=real(l,a,b)
        if s is not None: tot+=1; bad+=B-L(a,b)>s+1e-11*(1+abs(B))
print(sys.argv[1],"own less model's: most",np.max(np.abs(off)),"| verified",nb,"beaten",beat,"| moved, proven",tot,"gap too small",bad)
