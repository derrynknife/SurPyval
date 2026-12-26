import sys,time,re,warnings,numpy as np; warnings.simplefilter("ignore")
src=open("none.py").read(); exec(src[:src.index("def one(")])
r=np.random.default_rng([20461230,0]); n=14
for tag in ("late","from 0"):
    x=6*r.weibull(1.5,n)+.05; e=x*r.uniform(0,.8,n)*(r.random(n)<.7)*(tag=="late"); Z=r.normal(size=(n,1)); c=(r.random(n)<.3).astype(int); c[0]=0
    m=FIT["U"].fit(x,Z=Z,c=c,tl=np.where(e>0,e,-np.inf)); q=m.maximum_check(); print("user's class",tag,m.maximum,m.maximum_exists,"|",q.status,getattr(q,"by",None),"| its own ll at",-float(m.neg_ll()), None if q.params is None else -float(m.model.neg_ll(m.data,*q.params)),"|",q.why if hasattr(q,"why") else "")
# the issue's example
r=np.random.default_rng([102,47]); n=int(r.integers(12,80)); Z=r.integers(0,2,(n,2)).astype(float)
x=np.minimum(5*r.weibull(r.uniform(.6,4),n),r.exponential(size=n)/(.01+.1*Z.sum(axis=1)))+.02; tl=x*r.uniform(0,.95,n); last=np.quantile(x,r.uniform(.6,1)); c=(x>last).astype(int); x=np.minimum(x,last); k=tl<x; x,tl,c,Z=x[k],tl[k],c[k],Z[k]
for kw in ({},dict(init=[2.5,1.,.08,.08]),dict(init=[4.4,2.,.19,.23]),dict(center=True)): m=sp.WeibullAH.fit(x,Z,c=c,tl=tl,**kw); print("issue",np.round(m.params,4),-float(m.neg_ll()),m.maximum)
m=sp.WeibullAH.fit(x,np.c_[Z,Z[:,0]],c=c,tl=tl); print("issue, a covariate twice",np.round(m.params,4),-float(m.neg_ll()),m.maximum)
m=sp.WeibullAH.fit(x,np.c_[Z,r.normal(size=x.size)],c=c,tl=tl,fixed={"coef_2":0.}); print("issue, a coefficient held at 0",np.round(m.params,4),-float(m.neg_ll()),m.maximum)
for n in (300,2000):
    r=np.random.default_rng([20461230,98,n]); x=6*r.weibull(1.5,n)+.05; e=x*r.uniform(0,.8,n)*(r.random(n)<.7); Z=r.choice([0.,1.],(n,1)); c=(r.random(n)<.3).astype(int); c[np.argmax(x)]=1; Z[np.argmax(x)]=0
    for k in "WG":
        m=FIT[k].fit(x,Z=Z,c=c,tl=np.where(e>0,e,-np.inf)); t=time.time(); q=m.maximum_check(); print(n,k,m.maximum,m.maximum_exists,q.status,round(time.time()-t,1),"s",q.why[:90])
