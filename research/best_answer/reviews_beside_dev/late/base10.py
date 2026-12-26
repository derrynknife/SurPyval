import numpy as np,surpyval as sp,warnings; warnings.simplefilter("ignore")
for s in (10,42):
    r=np.random.default_rng([9180,s]); n=[20,60][s%2]; a=[.1,.03,-.02,.5][(s//2)%4]; own=s%3==1; kind=["right","left","both"][(s//3)%3]; X=[];T=[];L=[];ZZ=[]
    while len(X)<n:
        z=r.normal(size=2); e=r.exponential(); arg=1+a*e/(.05*np.exp(.5*z[0])); y=np.log(arg)/a if arg>0 else 1e6; tr=(r.uniform(5,40) if own else 25.) if kind!="left" else np.inf; tl=(r.uniform(0,8) if own else 3.) if kind!="right" else 0.
        if tl<y<tr and y<1e4: X.append(y);T.append(tr);L.append(tl);ZZ.append(z)
    x,tr,tl=map(np.array,(X,T,L))
    for k in (1.,7.,1e3): m=sp.Gompertz.fit(x*k,tr=tr*k,**({} if kind=="right" else {"tl":tl*k})); print(s,k,m.params*k,-m.neg_ll()+n*np.log(k),m.maximum)
