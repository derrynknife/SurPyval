import sys; sys.argv=['x','/dev/null','0','0']; exec(open('mp/opt.py').read())
from surpyval.univariate.parametric import _solved_shapes as Z
from scipy.optimize import minimize
np.seterr(all='ignore')
for i,mus in((14,(.4719051,.4903709)),(28,(1.42841,1.20582))):
    nm,lo,hi,n=two(i); print(i,np.c_[lo,hi].round(4).tolist(),n.tolist()); D=getattr(sp,nm)
    m=D.fit(xl=lo,xr=hi,n=n,solve=True); q=np.array([np.log(m.params[0]),np.log(m.params[1])])
    c=np.log(mus[0]); d=np.log(mus[1])-c; S=[]
    grid=c+d*np.linspace(-.6,1.8,25)
    def prof(l,q):
        for _ in range(4): z=minimize(lambda q:-own(nm,[q[0],q[1],l],lo,hi,n),q,method='Nelder-Mead',options=dict(xatol=1e-12,fatol=1e-13,maxiter=3000,initial_simplex=q+np.array([[0,0],[.01,0],[0,.01]]))); q=z.x
        return -z.fun,q
    top=exact(nm,m.params,lo,hi,n)
    for l in grid:
        v,q=prof(l,q); e=exact(nm,[np.exp(q[0]),np.exp(q[1]),np.exp(l)],lo,hi,n); S.append(e-top)
    print('mu',np.exp(grid).round(4).tolist()); print('below',np.round(S,6).tolist())
    sc=Z.rows_of(D,sp.SurpyvalData(xl=lo,xr=hi,n=n)); print('tops',[(float(v),float(np.exp(a[0])),w) for v,a,w in Z._humps(Z._family(D),sc)])
