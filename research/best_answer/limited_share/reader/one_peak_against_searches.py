# Theorems 5 and 6 on failures and running units, seed 5
import warnings,collections,time,numpy as np,surpyval as sp
from scipy import optimize
warnings.simplefilter('ignore')
rng=np.random.default_rng(5);C=collections.Counter();t0=time.time();i=0
F=['Normal','LogNormal','Gamma','Beta','InverseGaussian','Exponential','Rayleigh']
while time.time()-t0<50:
    i+=1;d=F[i%7];D=getattr(sp,d)
    k=int(rng.integers(2,7));r=int(rng.integers(1,4))
    x=np.r_[rng.uniform(.05,.8,k),rng.uniform(.05,.95,r)];c=np.r_[np.zeros(k),np.ones(r)].astype(int);n=np.r_[np.ones(k),rng.integers(1,30,r)].astype(int)
    try:m=D.fit(x,c=c,n=n,lfp=True)
    except Exception as e:C[d,'refused',type(e).__name__]+=1;continue
    ll=-float(m.neg_ll());q=np.asarray(m.params,float)
    pos=[j for j in range(len(q)) if not(d in('Normal','LogNormal') and j==0)]
    def nl(z):
        p=np.array(z[:-1]);p[pos]=np.exp(np.clip(p[pos],-30,30));s=1/(1+np.exp(-z[-1]))
        with np.errstate(all='ignore'):
            v=-(np.sum(np.log(s)+D.log_df(x[c==0],*p))+np.sum(n[c==1]*np.log1p(-s*np.exp(D.log_ff(x[c==1],*p)))))
        return v if np.isfinite(v) else 1e9
    z0=np.array(q);z0[pos]=np.log(z0[pos]);best=1e9
    for _ in range(4):
        z=np.r_[z0+rng.normal(0,1.5,len(q)),rng.normal(0,2)]
        o=optimize.minimize(nl,z,method='Nelder-Mead',options=dict(maxiter=1500,xatol=1e-7,fatol=1e-10));best=min(best,o.fun)
    over=-best-ll
    C[d,m.maximum,'BEATEN' if over>max(m.maximum_gap or 0,1e-6) else 'ok']+=1
    if over>1e-5:print(d,x.tolist(),c.tolist(),n.tolist(),over,m.maximum)
for k,v in sorted(C.items()):print(k,v)
