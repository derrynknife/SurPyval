import mpmath as mp,numpy as np,surpyval as sp
from surpyval.univariate.parametric import _expo_weibull_maximum as E
from surpyval.univariate.parametric._maximum_exists import failure_ranges
from surpyval.univariate.parametric._shape_profile import scaled
np.seterr(all='ignore'); mp.mp.dps=90
def ll(x,n,p):
    b,la,lam=p; mu=mp.exp(lam); return sum(c*(lam+mp.log(b)+(mu-1)*mp.log(-mp.expm1(-mp.exp(b*(y-la))))-mp.exp(b*(y-la))+b*(y-la)) for c,y in zip(n,[mp.log(mp.mpf(str(t))) for t in x]))
def polish(x,n,lam,p):  # Newton in (log b, la) at 90 digits; the function is concave in (b, b la), so a zero slope is the top
    f=lambda q,r:ll(x,n,(mp.exp(q),r,mp.mpf(lam))); q,r=mp.log(p[0]),p[1]
    for _ in range(12):
        g=[mp.diff(f,(q,r),(1,0)),mp.diff(f,(q,r),(0,1))]; H=[[mp.diff(f,(q,r),(2,0)),mp.diff(f,(q,r),(1,1))],[0,mp.diff(f,(q,r),(0,2))]]; d=H[0][0]*H[1][1]-H[0][1]**2
        s=((H[1][1]*g[0]-H[0][1]*g[1])/d,(H[0][0]*g[1]-H[0][1]*g[0])/d); q-=s[0]; r-=s[1]
        if abs(s[0])+abs(s[1])<mp.mpf(10)**-25: break
    return f(q,r),max(abs(g[0]),abs(g[1]))
for x,n,lams in (([.745,2.163,2.461,.278,.261,.7563,.7569,.7515,.7561],[3,4,1,5,8,4,3,2,8],[-6,-5,-4.5,-4,-3.8,-3.6,-3.4,-3.2,-3,-2.5,-1,3,8.3,12,30]),
                 ([1.127,.61,1.894,.699,.903,1.745,1.1356,1.135,1.1347,1.1493],[2,7,1,8,4,8,8,3,2,5],[-6,-5,-4,-3.4,-3.2,-3,-2.8,-2.6,-2.4,-2,-1,1,2,3.4,5,8,20])):
    D=scaled(*failure_ranges(sp.ExpoWeibull,sp.SurpyvalData(x,n=n))); s=E._path(D.rows,np.array(lams,float),(0.,1.,0.),3e-4); print()
    for i,l in enumerate(lams):
        a,b,_=E.params(D,(s.shape[i],s.rho[i],s.a[i])); v,g=polish(x,n,l,(mp.mpf(b),mp.log(mp.mpf(a)))); print('log mu',l,'profile',mp.nstr(v,12),'slope left',mp.nstr(g,2))
