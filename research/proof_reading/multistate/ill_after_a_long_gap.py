"""The corner ceiling of 'seen ill' in floating point, and the series for near equal rates."""
import numpy as np, mpmath as mp, warnings
from scipy.optimize import minimize
from surpyval.multistate import _illness_proof as I
mp.mp.dps=40; import sys; FAR=float((sys.argv+["200"])[1])
def seen(rows):
    t=np.array(sorted({r[0] for r in rows})); f=["aa","ab","ad","ad_at","bb","bd","bd_at"]; o={k:np.zeros(t.size) for k in f}
    for tt,k,n in rows: o[k][np.flatnonzero(t==tt)[0]]+=n
    return I.Seen(t,*[o[k] for k in f])
d=seen([(1.,"aa",40),(1.,"ab",40),(1.,"ad",40),(1.,"bb",40),(1.,"bd",60),(FAR,"ab",1)])
r=min((minimize(lambda v:-I.log_likelihood(d,np.exp(v[0]),np.exp(v[1]),1/(1+np.exp(-v[2]))),v0,method="Nelder-Mead",options=dict(xatol=1e-10,fatol=1e-12,maxiter=9000)) for v0 in ([0,0,0],[-1,0,1],[1,-1,0])),key=lambda q:q.fun)
l,m,p=np.exp(r.x[0]),np.exp(r.x[1]),1/(1+np.exp(-r.x[2])); best=-r.fun
print("best",l,m,p,best,"shortfall says",I.shortfall(d,l,m,p))
for f in (1.01,1.05,1.2):
    v=I.log_likelihood(d,l*f,m,p); print("rate of leaving times",f,": short of the best by",round(best-v,5),"; shortfall() says at most",I.shortfall(d,l*f,m,p))
g=lambda l,m,t:(mp.e**(-m*t)-mp.e**(-l*t))/(l-m)
for n in (1e4,1e5,1e6):
    d=seen([(1.,"ab",n)]); a,b,q=1.000999,1.0,.5; true=n*mp.log(mp.mpf(q)*mp.mpf(a)*g(mp.mpf(a),mp.mpf(b),1)); print("units",n,"log-likelihood too high by",float(mp.mpf(I.log_likelihood(d,a,b,q))-true),"; allowed for:",1e2*2.2e-16*(1+n+abs(float(true))))
from surpyval.multistate import PanelMultiState
x,i,s=[],[],[];u=0
for t,a,b,n in [(1.,"H","H",40),(1.,"H","I",40),(1.,"H","D",40),(1.,"I","I",40),(1.,"I","D",60),(FAR,"H","I",1)]:
    for _ in range(n): x+=[0,t]; i+=[u,u]; s+=[a,b]; u+=1
m=PanelMultiState.fit(x=x,i=i,s=s,transitions=[("H","I"),("H","D"),("I","D")])
print(m.maximum,m.params,-m.neg_ll(),m.maximum_check())
