import time,warnings; warnings.simplefilter("ignore"); import numpy as np; np.seterr(all="ignore")
from gen import *; r=np.random.default_rng(8102); t0=time.time(); W={}; n=0; cnt={}
def hess(L,at):
    d=at.size; H=np.zeros((d,d))
    for i in range(d):
        h=1e-5*max(1e-2,abs(at[i])); e=np.zeros(d); e[i]=h; H[i]=(8*(L.gradient(at+e)-L.gradient(at-e))-(L.gradient(at+2*e)-L.gradient(at-2*e)))/(12*h)
    return (H+H.T)/2
while time.time()-t0<70:
    law=list(LAWS)[n%3]; n+=1; D=data(r,law,p=int(r.integers(0,2)))
    if not len(D[5]): continue
    L=LAWS[law](D[0],*D[1:]); d=L.X.shape[1]+1; b=np.exp(r.normal()*1.2+.5); at=np.r_[r.normal(size=d-1)*3,b]
    if law=="probit": at=np.r_[at[:-1]*b,b*b]
    S=np.tril(r.normal(size=(d,d)))*np.exp(r.normal()*1.5-2); R=1.0; N=L.above(at,S,R)
    if N is None or not np.isfinite(N).all(): cnt["none"]=cnt.get("none",0)+1; continue
    for _ in range(6):
        w=r.normal(size=d); w/=np.linalg.norm(w)/r.choice([.2,.7,1.]); p=at+S@w; 
        if p[-1]<1e-3: continue
        H=hess(L,p); 
        if not np.isfinite(H).all(): continue
        sc=1+np.abs(H).max(); q=np.linalg.eigvalsh(H-N).max()/sc; W[law]=max(W.get(law,-9),q); cnt[law]=cnt.get(law,0)+1
print("above: largest eigenvalue of second derivative less N (relative)",W,cnt)
