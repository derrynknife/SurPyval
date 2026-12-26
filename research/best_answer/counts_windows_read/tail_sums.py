"""log sum_{y>=k} w_k(y): error against the size 1 + |t| that 32 units are allowed for, by region."""
import sys,time,numpy as np,mpmath as mp
from ref import loglik
from surpyval.univariate.parametric import _negative_binomial_windows as nbw
part=int(sys.argv[1]); rng=np.random.default_rng([773,part]); t0=time.time(); W=[]
R=nbw._Rows(*np.array([[1.,1.,0.,np.inf,1.]]).T); inf=np.inf; tot=0
while time.time()-t0<45:
    k=int(np.exp(rng.uniform(0,np.log([60,400,1200,3000][part]))))
    u=[-200.,rng.uniform(-60,0),rng.uniform(0,np.log(k)+1),np.log(k)+rng.uniform(-.5,1.5)][int(rng.integers(4))]
    v=-np.exp(rng.uniform(-16,3.5))
    t=float(R.tails(np.array([k]),np.array([u]),np.array([v]))[0,0]); tot+=1
    if not np.isfinite(t): continue
    with mp.workdps(260): a,q=mp.exp(mp.mpf(float(u))),mp.exp(mp.mpf(float(v)))
    f=loglik([(k,k,k,inf,1.)],a,q,260)
    if f is None: continue
    err=float(abs(t+f)); W.append((err/(32*2.22e-16*(1+abs(t))),err,k,float(u),float(v),t))
W.sort(reverse=True)
print("part",part,"points",tot,"beyond",sum(w[0]>1 for w in W),"at u=-200:",sum(w[0]>1 and w[3]==-200 for w in W),"at u>0:",sum(w[0]>1 and w[3]>0 for w in W),"max err %.3g"%max(w[1] for w in W))
for w in W[:3]: print("  %.3g err %.3g k %d u %.4g v %.4g t %.4g"%w)
for w in sorted([w for w in W if w[3]>0],reverse=True)[:2]: print("  u>0: %.3g err %.3g k %d u %.4g v %.4g t %.4g"%w)
