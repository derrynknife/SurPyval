"""Cure fits: is any parameter set likelier than the fit? Own likelihood, many starts."""
import pickle,sys,numpy as np,time
from scipy.optimize import minimize
from scipy.special import gammaln,gammaincc,log_ndtr,expit
from collections import Counter
np.seterr(all="ignore"); R=pickle.load(open(sys.argv[1],"rb"));C=Counter();rng=np.random.default_rng(9)
def nll(k,x,c,z,mode,v):
    # v: a (log scale), b (log shape), coef life, logit share, coef share ; mode life/share/both
    a,b,g,s,h=v; 
    if mode=="share": g=0
    if mode=="life": h=0
    a=a+g*z; L=np.log(x)
    if k=="E": lf,ls=-a-x/np.exp(a),-x/np.exp(a)
    elif k=="G": K=np.exp(b);r=np.exp(-a);lf=K*np.log(r)-gammaln(K)+(K-1)*L-r*x;ls=np.log(gammaincc(K,r*x))
    else:
        q=np.exp(b)*(L-a)
        if k=="W": lf,ls=q-np.exp(q)+b-L,-np.exp(q)
        if k=="O": lf,ls=q-2*np.logaddexp(0,q)+b-L,-np.logaddexp(0,q)
        if k=="L": lf,ls=-q*q/2-.5*np.log(2*np.pi)+b-L,log_ndtr(-q)
    t=s+h*z; lp=-np.logaddexp(0,-t); lq=-np.logaddexp(0,t)
    w=-np.sum(np.where(c==0,lp+lf,np.logaddexp(lq,lp+ls))); return w if np.isfinite(w) else 1e10
T=time.time()
for key,r in R.items():
    if r["v"] is None or time.time()-T>float(sys.argv[2]): continue
    k,mode=key[1].split(); x,c,z=r["d"]["x"],r["d"]["c"],r["d"]["Z"][:,0]; best=(1e9,None)
    zz=(z-z.mean()); 
    for j in range(8):
        v0=[np.log(x.mean())+rng.normal(0,.7),rng.normal(.3,.5),rng.normal(0,.5),[3,0,8,-1][j%4],rng.normal(0,1)]
        o=minimize(lambda v:nll(k,x,c,zz,mode,v),v0,method="Nelder-Mead",options=dict(maxiter=4000,xatol=1e-8,fatol=1e-10,adaptive=True)); o=minimize(lambda v:nll(k,x,c,zz,mode,v),o.x,method="Nelder-Mead",options=dict(maxiter=4000,xatol=1e-9,fatol=1e-11))
        if o.fun<best[0]: best=(o.fun,o.x)
    gain=-best[0]-r["v"]; at1=any("lfp_p = 1" in w or "lfp_p=1" in w or "end of" in w for w in r["w"])
    C[mode,r["m"],"at 1" if at1 else "", "better by %s"%(">0.01" if gain>.01 else ">1e-4") if gain>1e-4 else "best" if gain>-1e-4 else "own search short"]+=1
    if gain>1e-4 and r["m"]!="no finite maximum": print(key,r["m"],r["ex"],"fit",round(r["v"],5),r["p"].round(4),"better by",round(gain,5),"at",best[1].round(3),[w[:120] for w in r["w"]],flush=True)
for q in sorted(C.items(),key=str): print(q)
