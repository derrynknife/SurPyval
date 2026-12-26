"""Units at 0 with a Normal baseline: where 'none', the likelihood along the path, 400 digits."""
import numpy as np, mpmath as mp, warnings
from surpyval import NormalAH
warnings.simplefilter("ignore"); mp.mp.dps=400
from surpyval.univariate.regression.additive_hazards import _earlier_ridge as E,_ridge as R
rng=np.random.default_rng(9); n=0; ok=0; none=0
def S(z): return mp.erfc(z/mp.sqrt(2))/2
for _ in range(1500):
    m=int(rng.integers(5,8)); x=np.r_[0,rng.integers(1,9,m-1)].astype(float); c=np.r_[rng.integers(0,2),rng.integers(0,3,m-1)>1].astype(int)
    if not (c[1:]==0).any(): continue
    Z=rng.choice([-1,0,1,2],size=(m,2)).astype(float)
    from types import SimpleNamespace as N
    e=np.zeros(0); z0=np.zeros((0,2))
    D=N(Z=Z,t=np.full((m,2),[-np.inf,np.inf]),mask_i=np.zeros(m,bool),x_o=x[c==0],Z_o=Z[c==0],n_o=np.ones((c==0).sum()),x_r=x[c==1],Z_r=Z[c==1],n_r=np.ones((c==1).sum()),x_l=e,Z_l=z0,n_l=e,x_il=e,x_ir=e,Z_i=z0,n_i=e,x_tl=e,x_tr=e,Z_t=z0,n_t=e)
    r=R.find_ridge(NormalAH,D,np.r_[4.,2.,0,0],set())
    if r is None: continue
    n+=1
    if not E.gathers_last(D,-np.inf,r,[0,1]): continue
    L=E._exact_lifts(D,-np.inf,r,[0,1]); pos,sig=R._signs(D,r.x_star,-np.inf,L); d=R._feasible(pos,sig,r.coef,[0,1]); d=d*.01/max(1e-12,abs(d).max()); none+=1; v=[]
    for s in (.4,.2,.1):
        A=mp.mpf(r.x_star); H=lambda t:-mp.log(S((t-A)/s)); h=lambda t: mp.exp(-((t-A)/s)**2/2)/mp.sqrt(2*mp.pi)/s/S((t-A)/s)
        b=[mp.mpf(float(q)) for q in d]
        for q,u in L: b=[p+H(mp.mpf(q))/q*mp.mpf(float(w)) for p,w in zip(b,u)]
        l=mp.mpf(0)
        for t,k,z in zip(x,c,Z):
            t=mp.mpf(t); w=sum(p*int(y) for p,y in zip(b,z)); hz=h(t)+w; cu=H(t)+t*w
            if hz<-1e-12 or cu<-1e-12: l=mp.mpf("-inf"); break
            l+= (mp.log(hz) if k==0 else 0)-cu
        v.append(l)
    if v[2]>v[1] and v[2]>-1e9: ok+=1
    else: print("NOT",x,c,Z.tolist(),L,d,[float(q) for q in v])
print("ridges",n,"none",none,"rise",ok)
