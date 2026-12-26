import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
# all units die at log age y; n events each at ages before; recurrent power law, A = exp(a + b y); log-normal frailty
xs,ws=np.polynomial.legendre.leggauss(6000)
def logL(p,y,n,s):
    # p=(a,b,sigma,c,rho,q): y = c - rho z + q e
    a,b,sg,c,rho,q=p; out=0
    z=9*xs;w=9*ws*norm.pdf(z)
    for yi,ni,si in zip(y,n,s):
        e=(yi-c+rho*z)/q
        T=np.exp(np.clip(e,-700,300)-np.exp(np.clip(e,-700,300)))/q
        A=np.exp(a+b*yi)
        lr=ni*(a+np.log(b))+b*si+ni*sg*z-A*np.exp(sg*z)
        m=lr.max(); out+=m+np.log(np.sum(w*T*np.exp(lr-m)))
    return out
def limit(y,n,s):
    r=y.std();c=y.mean();N=np.sum(norm.logpdf(y,c,r))
    def f(p):
        a,lb,g=p;b=np.exp(lb);zz=(y-c)/r;mu=np.exp(a+b*y+g*zz)
        return -np.sum(n*(a+lb+g*zz)+b*s-mu)
    m=minimize(f,[0,0,0],method="BFGS",options=dict(gtol=1e-9)).x
    mu=np.exp(m[0]+np.exp(m[1])*y+m[2]*(y-c)/r)
    return N-f(m),m,mu,c,r
rng=np.random.default_rng(11)
for kind in ("alike","spread"):
    G=8;y=np.sort(rng.normal(size=G))*.5
    lam=np.exp(1.5+y-0.8*y); n=np.round(lam) if kind=="alike" else rng.poisson(lam*rng.gamma(1,1,G))
    s=np.array([np.sum(yi+np.log(rng.uniform(size=int(k)))) for yi,k in zip(y,n)])
    B,m,mu,c,r=limit(y,n,s);D=m[2]**2*np.sum((n-mu)**2-mu)
    g=np.euler_gamma
    for k in (20,40,80):
        q=1/k
        # sigma z = -m2 (y-c)/r with rho=r: y=c-rho z => (y-c)/r=-z
        def f(p): return -logL([p[0],np.exp(p[1]),p[2],p[3],p[4],q],y,n,s)
        x0=np.array([m[0],m[1],-m[2],c+g*q,r])
        o=minimize(f,x0,method="Nelder-Mead",options=dict(initial_simplex=np.vstack([x0]+[x0+np.eye(5)[i]*2e-2 for i in range(5)]),maxiter=700,xatol=1e-6,fatol=1e-9))
        print(kind,k,"k^2 (L-B)",round(-o.fun*k*k-B*k*k,3),"predicted",round(D*np.pi**2/12/r**2,3))
