import numpy as np,surpyval as sp,warnings
import surpyval.utils.untold as U
r=np.random.default_rng(0);x=r.weibull(2,60)*9;z=np.zeros(60);z[0]=1;w=r.gamma(3,1,60)
def q(l,f):
    with warnings.catch_warnings(record=True) as W: warnings.simplefilter("always"); f()
    print(l,[str(a.message)[:70] for a in W if "effective" not in str(a.message)])
m=sp.WeibullPH.fit(x,z,w=w); q("lone, summary",m.summary); q("lone, se",m.standard_errors); q("lone, summary again",m.summary)
k=sp.WeibullPH.fit([12.,20,33],[0.,1,0],w=[1.,2,1.5]); q("count, summary",k.summary); q("count, cb",lambda:k.cb([5.],[[0.]]))
for N in(100,400,2000):
    r=np.random.default_rng(N); arm=(r.random(N)<.5)*1.; g=r.normal(size=N); one=np.zeros(N); one[0]=1; x=r.weibull(2,N)*10*np.exp(-.3*arm-.2*g); c=(r.random(N)<.3)*1; c[0]=0; w=r.gamma(3,1,N)
    warnings.simplefilter("ignore"); m=sp.WeibullPH.fit(x,np.column_stack([arm,g,one]),c=c,w=w)
    for t in(.1,.12,.15): U.TOUCHES=t; print(N,t,sp.direct_adjustment(m,0,[0.,1.]).cb([5.],0.).round(4).tolist(),np.isnan(m.standard_errors()).astype(int),m.cb([5.],[[0,.1,1.]]))
