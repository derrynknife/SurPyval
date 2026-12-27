"""The robust covariance of a weighted Gompertz with late entry, by the rows' own slopes in 40 digits."""
import numpy as np,surpyval as sp,warnings,mpmath as mp; warnings.simplefilter("ignore"); mp.mp.dps=40; r=np.random.default_rng([271226,92]); W=0
for i in range(40):
    m=int(r.choice([12,30])); x=r.weibull(1.8,m)*10+1; c=(r.uniform(size=m)<.3)*1; c[0]=0; tl=np.where(r.uniform(size=m)<[.5,1][i%2],x*r.uniform(.1,.9,m),0); w=r.uniform(.2,3,m); M=sp.Gompertz.fit(x,c=c,tl=tl,w=w); a,b=map(mp.mpf,map(float,M.params))
    def ll(j,a,b): return (mp.log(b)+a*x[j] if c[j]==0 else 0)-b*(mp.exp(a*x[j])-mp.exp(a*tl[j]))/a
    h=mp.mpf(10)**-12; J=np.zeros((2,2)); H=np.zeros((2,2)); wm=w
    for j in range(m):
        s=np.array([float((ll(j,a+h,b)-ll(j,a-h,b))/2/h),float((ll(j,a,b+h*b)-ll(j,a,b-h*b))/2/h/b)]); J+=wm[j]**2*np.outer(s,s)
        k=b*h; aa=(ll(j,a+h,b)+ll(j,a-h,b)-2*ll(j,a,b))/h**2; bb=(ll(j,a,b+k)+ll(j,a,b-k)-2*ll(j,a,b))/k**2; ab=(ll(j,a+h,b+k)-ll(j,a+h,b-k)-ll(j,a-h,b+k)+ll(j,a-h,b-k))/4/h/k; H-=wm[j]*np.array([[aa,ab],[ab,bb]],float)
    V=np.linalg.inv(H)@J@np.linalg.inv(H); got=np.asarray(M.covariance() if callable(getattr(M,"covariance",None)) else M._covariance); q=got/V; W=max(W,abs(q/q[0,0]-1).max()); 
    if i<4: print(q.tolist(),m/(m-1),M.maximum)
print("entries' ratios agree to",W)
