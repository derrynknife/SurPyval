"""ExponentialPH on late closing windows: is the fit at the highest peak?"""
import pickle,sys,numpy as np
from collections import Counter
from scipy.optimize import minimize
np.seterr(all="ignore")
def ll(d,a,g):
    x=d["X"][:,0]; T=d["tr"]; z=d["Z"][:,0]; s=a[...,None]+g[...,None]*z; k=np.exp(s); u=k*T
    w=np.where(np.isinf(T),0,np.where(u<.7,np.log(-np.expm1(-u)),np.log1p(-np.exp(-u))))
    w=np.where(np.isfinite(T)&(u<1e-15),s+np.log(np.where(np.isfinite(T),T,1)),w)
    return np.sum(d["n"]*(s-k*x-w),axis=-1)
C=Counter()
for f in sys.argv[1:]:
    N=pickle.load(open(f,"rb"))
    for k,r in N.items():
        if k[1]!="ExponentialPH" or r["v"] is None: continue
        d=r["d"]; A,G=np.meshgrid(np.linspace(-25,25,251),np.linspace(-25,25,251),indexing="ij")
        v=ll(d,A,G); v=np.where(np.isfinite(v),v,-np.inf); m=v.copy()
        pad=np.pad(v,1,constant_values=-np.inf); top=np.ones(v.shape,bool)
        for i in(-1,0,1):
            for j in(-1,0,1):
                if i or j: top&=v>=np.roll(np.roll(pad,i,0),j,1)[1:-1,1:-1]
        top[[0,-1]]=False; top[:,[0,-1]]=False
        best=[]
        for i,j in zip(*np.nonzero(top)):
            q=minimize(lambda p:-ll(d,np.array(p[0]),np.array(p[1])),[A[i,j],G[i,j]],method="Nelder-Mead",options=dict(xatol=1e-9,fatol=1e-11,maxiter=2000)); best.append((-q.fun,*q.x))
        best.sort(reverse=True); 
        two=[b for i,b in enumerate(best) if i==0 or b[0]<best[i-1][0]-1e-6]
        hi=best[0][0]-r["v"] if best else np.nan; edge=max(v[0].max(),v[-1].max(),v[:,0].max(),v[:,-1].max())
        C[r["m"],r["ex"],"peaks %d"%len(two),"at top" if hi<1e-5 else "below"]+=1
        if hi>1e-5 or (len(two)>1): print(f,k[0],r["m"],r["ex"],"fit %.5f"%r["v"],[tuple(np.round(b,3)) for b in two],"edge %.4f"%edge,"warn",len(r["w"]),"others",[round(float(o[1]),4) for o in r["o"]])
for q in sorted(C.items(),key=str): print(q)
