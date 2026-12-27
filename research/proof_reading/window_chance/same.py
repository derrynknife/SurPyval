"""Ordinary fits of the package's Weibull and LogLogistic, to the last digit."""
import sys,json,warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore"); out=[]
for i in range(240):
    r=np.random.default_rng([20461261,i]); n=int(r.integers(4,40)); x=10**r.uniform(-8,8)*r.weibull(r.choice([.05,.3,1,3]),n)+0.; c=(r.random(n)<.3).astype(int); c[0]=0; Z=r.normal(size=(n,1))
    if i%7==0: x[1]=0. ; c[1]=1
    f=[sp.Weibull,sp.LogLogistic,sp.WeibullPH,sp.WeibullAFT,sp.LogLogisticPO if hasattr(sp,"LogLogisticPO") else sp.WeibullPO,sp.WeibullAH][i%6]
    try:
        m=f.fit(x,c=c) if i%6<2 else f.fit(x,Z=Z,c=c); out.append([i,m.maximum,float(m.neg_ll()),np.asarray(m.params,float).tolist()])
    except Exception as e: out.append([i,type(e).__name__,None,str(e)[:60]])
json.dump(out,open(sys.argv[1],"w"))
