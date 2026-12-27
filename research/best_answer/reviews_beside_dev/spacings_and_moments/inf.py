"""The product of spacings of a WeibullAFT over the coefficient too: does its best value lie at infinity? (one covariate, best baseline at each)"""
import numpy as np,surpyval as sp,warnings; warnings.simplefilter("ignore"); print(sp.__file__)
from surpyval.univariate.parametric.fitters.spacings_proof import spacings_of
def V(l):  # best over baselines, of logs l: Gumbel by spacings (same product)
    l=(l-l.mean())/l.std(); m=sp.Gumbel.fit(l,how="MPS"); F=np.r_[0,sp.Gumbel.ff(np.sort(l),*m.params),1]; return np.log(np.diff(F)).sum(),m.maximum
r=np.random.default_rng([271226,5]); no=0
for i in range(200):
    n=int(r.choice([3,4,6])); Z=r.normal(size=n); y=np.log(r.weibull(1.5,n)*5)
    lim=max(V(Z)[0],V(-Z)[0]); s=(y.std()/Z.std()); g=np.r_[-np.geomspace(1e4,1e-3,150),0,np.geomspace(1e-3,1e4,150)]*s
    v=np.array([V(y+t*Z)[0] for t in g]); 
    if lim>v[(abs(g)<1e3*s)].max()+1e-6:
        no+=1
        if no<4:
            m=sp.WeibullAFT.fit(np.exp(y),Z,how="MPS"); b=V(y+float(m.phi_params[0])*Z)[0]; print(i,"n",n,"limit",lim,"best at |t|<1e3",v[(abs(g)<1e3*s)].max(),"at 1e1,1e2,1e3,1e4",[max(V(y+q*t*s*Z)[0] for q in(-1,1)) for t in(1e1,1e2,1e3,1e4)],"the fit",b,m.maximum_exists,m.maximum_check().status,"x",np.exp(y).tolist(),"Z",Z.tolist())
print("highest only at infinity in",no,"of 200")
