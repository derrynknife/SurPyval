import sys; sys.argv=['x','/dev/null','joint','0','1','0']; exec(open('lf/fits.py').read().split('if __name__')[0]); warnings.simplefilter('ignore'); np.seterr(all='ignore')
from scipy.optimize import minimize
m=joint(1)[0](); L=m._lik; P=np.array(m._p(),float); best=float(L(P)); n=list(m.parameter_names); print(n,P,best); j=3
G=lambda t: m._region().neg_ll_grad(t) if False else None
def full(z,v): return np.array([np.exp(z[0]),np.exp(z[1]),np.exp(z[2]),v,z[3]**2,z[4]])

X=np.exp(1.5)
# coordinates: log r0, log r1, H = shape*log(X/scale), log(theta), alpha: all of ordinary size along the ridge
def full(z,v): return np.array([np.exp(z[0]),np.exp(z[1]),X*np.exp(-z[2]/v),v,np.exp(z[3]),z[4]])
def go(z,v):
    def f(z):
        t=full(z,v); r=float(L(t)); 
        if not np.isfinite(r): return 1e10,np.zeros(5)
        g=L.slopes(t); return r,np.array([g[0]*t[0],g[1]*t[1],-g[2]*t[2]/v,g[4]*t[4],g[5]])
    for _ in range(4): y=minimize(f,z,jac=True,method='BFGS',options=dict(gtol=1e-9,maxiter=500)); z=y.x
    return y.fun,z
z=np.array([np.log(P[0]),np.log(P[1]),P[3]*np.log(X/P[2]),np.log(P[4]),P[5]]); r=np.random.default_rng(1)
for v in [1.4,1,.5,.2,.1,.05,.03,.02,.015,.012,.0105,.00982,.009,.008,.007,.006]:
    out=[go(z,v)]+[go(z+r.normal(size=5)*[.3,.3,.6,1,.5],v) for _ in range(4)]; b=min(out,key=lambda q:q[0]); z=b[1]; t=full(z,v)
    print(v,'deviance %.6f'%(2*(b[0]-best)),'scale %.3g theta %.4g alpha %.4g'%(t[2],t[4],t[5]),flush=True)
