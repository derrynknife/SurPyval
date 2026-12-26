import mpmath as mp,surpyval as sp,warnings,numpy as np
mp.mp.dps=40; warnings.simplefilter('ignore')
def gg(x,n,Q):  # failures alone: the profile of the log-likelihood on the log ages at a shape, by its closed form
    v=[mp.log(mp.mpf(str(t)))*(1 if Q>0 else -1) for t in x]; N=sum(n); k=1/mp.mpf(Q)**2; mean=sum(a*b for a,b in zip(n,v))/N; v=[a-mean for a in v]
    D=lambda b:mp.log(sum(a*mp.exp(b*t) for a,t in zip(n,v))/N)
    d=lambda b:1/b-k*sum(a*t*mp.exp(b*t) for a,t in zip(n,v))/sum(a*mp.exp(b*t) for a,t in zip(n,v))   # falls: D is convex
    lo,hi=mp.mpf(10)**-6,mp.mpf(1)
    while d(hi)>0: hi*=2
    for _ in range(130): m=(lo+hi)/2; lo,hi=(m,hi) if d(m)>0 else (lo,m)
    return N*(mp.log(lo)+k*mp.log(k)-k-mp.loggamma(k)-k*D(lo))
def walk(f,q): v=[f(t) for t in q]; return [(float(q[i]),mp.nstr(v[i],10),'peak' if v[i]>v[i-1] and v[i]>v[i+1] else 'valley') for i in range(1,len(q)-1) if (v[i]-v[i-1])*(v[i+1]-v[i])<0]
x,n=[1.577,3.027,.259,.202,.104],[8,2,3,5,2]
print('GG',walk(lambda q:gg(x,n,q),[mp.mpf(i)/20 for i in range(-160,161) if i]))
m=sp.GeneralizedGamma.fit(x,n=n); J=sum(a*np.log(b) for a,b in zip(n,x)); print('  fit Q',m.params[2],'ll on the log ages',-m.neg_ll()+J,m.maximum)
def ew(x,n,lam): # profile over (beta, alpha) at log mu, concave: Newton by nested golden search in doubles is enough to see it, values in mp
    from surpyval.univariate.parametric import _expo_weibull_maximum as E
    from surpyval.univariate.parametric._maximum_exists import failure_ranges
    from surpyval.univariate.parametric._shape_profile import scaled,climb
    D=scaled(*failure_ranges(sp.ExpoWeibull,sp.SurpyvalData(x,n=n))); s=E._path(D.rows,np.array(lam),(0.,1.,0.),3e-4); out=[]
    for i,l in enumerate(lam):
        a,b,mu=(mp.mpf(float(t)) for t in E.params(D,(s.shape[i],s.rho[i],s.a[i]))); out.append((l,mp.nstr(sum(c*(mp.log(mu*b)+(mu-1)*mp.log(-mp.expm1(-(t/a)**b))-(t/a)**b+b*mp.log(t/a)) for c,t in zip(n,[mp.mpf(str(t)) for t in x])),10),'ceiling here %.6f'%(D.on_the_ages(s.high[i])+sum(c*np.log(t) for c,t in zip(n,x)))))
    return out
x,n=[.745,2.163,2.461,.278,.261,.7563,.7569,.7515,.7561],[3,4,1,5,8,4,3,2,8]
print('EW',*ew(x,n,[-7.,-5.,-3.2,-1.5,-1.,-.5,2.,8.3,60.,130.]),sep='\n   ')
m=sp.ExpoWeibull.fit(x,n=n); print('  fit',m.params,'log mu',np.log(m.params[2]),-m.neg_ll()+sum(a*np.log(b) for a,b in zip(n,x)),m.maximum)
