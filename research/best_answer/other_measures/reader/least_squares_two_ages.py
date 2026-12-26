"""MSE on two different ages with ties: the sum of squares above 0 (a member passes through both points)."""
import sys,warnings,numpy as np,surpyval as sp
rng=np.random.default_rng(15); warnings.simplefilter("ignore"); bad=[]
for i in range(600):
    x=np.sort(np.exp(rng.normal(0,1,2)))*rng.choice([1,1e4,1.2e7,1e9]); n=rng.integers(1,6,2); d=(sp.Weibull,sp.LogNormal,sp.LogLogistic,sp.Normal)[i%4]
    m=d.fit(x,n=n,how="MSE"); at=np.array([n[0],n[1]]); N=n.sum()
    p=1-np.exp(-np.cumsum([sum(1/(N-j) for j in range(n[0])),sum(1/(n[1]-j) for j in range(n[1]))]))
    q=1-np.exp(-np.cumsum([n[0]/N,1.])); S=min(np.sum((m.ff(x)-v)**2) for v in (p,q))
    if S>1e-6: bad.append((round(float(S),4),d.name,x.tolist(),n.tolist()))
print(sys.argv[1],len(bad),"of 600 above 1e-6",sorted(bad,reverse=True)[:3])
