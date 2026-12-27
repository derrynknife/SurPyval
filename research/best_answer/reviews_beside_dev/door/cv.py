"""The covariance of the tied Gumbel, by mpmath."""
import mpmath as mp,numpy as np,surpyval as sp; mp.mp.dps=50
exec(open("door.py").read().split("for law,oc in LAWS")[0].split("LAWS=")[1].split("\n",1)[1])
r=np.random.default_rng([9900,0,6]); n=18; x=ages("Gumbel",r,n); i=np.arange(n); X=np.where(i<9,x[1],x); c=np.where(i%4==3,1,0); N=np.where(i%5==0,10**6,1); tl=x.min()-.2*np.ptp(x)
m=sp.Gumbel.fit(X,c=c,n=N,tl=tl); print(m.optimizer,m.params,np.asarray(m.covariance() if callable(getattr(m,"covariance",None)) else m.hess_inv).ravel())
def L(a,b): return mp.fsum(int(N[j])*((0 if c[j] else (mp.mpf(float(X[j]))-a)/b-mp.log(b))-mp.exp((mp.mpf(float(X[j]))-a)/b)+mp.exp((mp.mpf(float(tl))-a)/b)) for j in range(n))
s=mp.findroot(lambda a,b:[mp.diff(L,(a,b),(1,0)),mp.diff(L,(a,b),(0,1))],tuple(map(float,m.params)))
H=mp.matrix([[mp.diff(L,(s[0],s[1]),(2,0)),mp.diff(L,(s[0],s[1]),(1,1))],[mp.diff(L,(s[0],s[1]),(1,1)),mp.diff(L,(s[0],s[1]),(0,2))]]); print("true",[mp.nstr(v,10) for v in s],[mp.nstr(v,10) for v in -H**-1])
