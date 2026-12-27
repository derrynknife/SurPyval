"""Coverage, width and openness of the 95% bounds late, where few are left,
beside the delete-nothing bootstrap spread of log S; 400 samples a row, seeds
[91, share, sample] fixed first."""
import sys,warnings,numpy as np,surpyval as sp; warnings.simplefilter("ignore")
ages=np.array([8.,12.,16.,20.]); true=np.exp(-(ages/10)**2)
for share in (0.,.3,.6):
  for step in (1,2):
    H=np.zeros((2,4)); W=np.zeros((2,4)); O=np.zeros((2,4)); N=np.zeros((2,4)); L=[]; V=[[],[]]
    for s in range(400):
        r=np.random.default_rng([91,int(100*share),step,s]); T=10*r.weibull(2,60); out=np.where(r.random(60)<share,r.uniform(0,20,60),np.inf)
        x=np.floor(T/step)[:,None]*step+np.array([0.,step]); c=np.full(60,2); g=out<x[:,1]; x[g]=(np.floor(out[g]/step)*step)[:,None]; c[g]=1
        M=sp.Turnbull.fit(x,c=c,turnbull_estimator="Kaplan-Meier"); S=M.sf(ages); L.append(np.where(S>0,np.log(np.where(S>0,S,1)),np.nan))
        now=M.greenwood; was=sp.Turnbull._compute_var("Kaplan-Meier",M.r,M.d)
        k=np.clip(np.searchsorted(M.x,ages,side="right")-1,0,None)
        for j,v in enumerate((was,now)):
            M.greenwood=v; cb=np.asarray(M.cb(ages)); ok=np.isfinite(cb).all(1); N[j]+=~ok; H[j]+=ok&(cb[:,0]<=true)&(true<=cb[:,1]); W[j]+=np.where(ok,cb[:,1]-cb[:,0],0); O[j]+=ok&(cb[:,1]-cb[:,0]>.95); V[j].append(np.where(S>0,v[k],np.nan))
    print(f"withdrawn {share} step {step}")
    for j,nm in enumerate(("before","now   ")): print("  ",nm,"held where given",np.round(H[j]/(400-N[j]),3),"undefined",N[j].astype(int),"wider than .95:",O[j].astype(int),"width",np.round(W[j]/(400-N[j]),3),"mean se",np.round(np.sqrt(np.nanmedian(V[j],0)),2))
    print("    spread of log S over the samples",np.round(np.nanstd(L,0),2))
