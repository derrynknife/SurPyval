"""Panel counts: is any mean function, or coefficient, above the proven gap?"""
import sys,warnings;import numpy as np;from collections import Counter
from scipy.optimize import minimize
from surpyval.recurrent import PanelCountMCF,PanelCountRegression
r=np.random.default_rng(int(sys.argv[1]));C=Counter();warnings.simplefilter("ignore")
for k in range(int(sys.argv[2])):
    U=int(r.integers(2,12));T=np.sort(r.choice(np.arange(1,30),int(r.integers(2,7)),replace=False)).astype(float);d=[0,0,1,2][k%4];x,i,n,Z=[],[],[],[];sc=[1,1,30,1000][int(r.integers(0,4))]
    for u in range(U):
        t=np.sort(r.choice(T,int(r.integers(1,len(T)+1)),replace=False));z=np.round(r.normal(size=max(d,1)),2);m=np.diff(np.r_[0,t])*.2*np.exp(.5*z.sum()*(d>0))*r.choice([1,1,0])
        x+=list(t);i+=[u]*len(t);n+=list(r.poisson(m*sc));Z+=[z]*len(t)
    x,i,n,Z=np.array(x),np.array(i),np.array(n),np.array(Z)
    for how in("MLE","pseudo"):
        try: M=PanelCountMCF.fit(x,n,i=i,how=how) if not d else PanelCountRegression.fit(x,Z,n,i=i,how=how)
        except Exception as e:C[d,how,type(e).__name__]+=1;last=str(e)[:90];continue
        C[d,how,M.maximum]+=1
        if M.maximum!="verified": continue
        g=np.asarray(M.x,float);lam=np.asarray(M.mcf_hat if not d else M.baseline_hat,float);pos={t:j for j,t in enumerate(g)};b0=np.asarray(M.params if d else [],float)
        if d and not np.all(np.isfinite(b0)): C["aliased"]+=1;continue
        prev=np.array([ (pos[x[j-1]] if j and i[j-1]==i[j] else -1) for j in range(len(x))]);cur=np.array([pos[t] for t in x])
        def L(b,l):
            L0=np.r_[l,0.];e=np.exp(Z@b) if d else 1.
            with np.errstate(all="ignore"):
                if how=="MLE": m=(L0[cur]-L0[prev])*e;N=n
                else:
                    m=L0[cur]*e;N=np.array([n[(i==i[j])&(x<=x[j])].sum() for j in range(len(x))])
                return float(np.sum(np.where(N>0,N*np.log(np.where(m>0,m,1e-300)),0)-m))
        here=L(b0,lam);J=len(g);p=len(b0)
        def f(v): 
            q=-L(v[:p],np.cumsum(np.exp(v[p:])));return q if np.isfinite(q) else 1e12
        best=here
        for st in(np.r_[b0,np.log(np.diff(np.r_[0,lam])+1e-6)],np.r_[r.normal(size=p),r.normal(size=J)+np.log(max(lam[-1],.1)/J)]):
            for _ in range(2):
                q=minimize(f,st,method="L-BFGS-B",bounds=[(-50,50)]*p+[(-40,40)]*J,options=dict(ftol=1e-15,gtol=1e-9,maxiter=600,maxfun=60000));st=q.x
            best=max(best,-q.fun)
        if best>here+M.maximum_gap+1e-9*(1+abs(here)): print("FALSE",k,d,how,best-here,M.maximum_gap)
print({str(a):b for a,b in sorted(C.items(),key=str)},locals().get("last"))
