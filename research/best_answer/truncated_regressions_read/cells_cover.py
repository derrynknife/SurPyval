import time,warnings; warnings.simplefilter("ignore"); import numpy as np; np.seterr(all="ignore")
from gen import *; from surpyval.utils import covering_proof as cp
r=np.random.default_rng(8103); t0=time.time(); worst=0; pts=0; missed=0; runs=0
def member(T,fin,x):
    V=T.shape[1]; M=np.concatenate([np.swapaxes(T,1,2),fin[:,None,:].astype(float)],1); y=np.broadcast_to(np.r_[x,1.],(len(T),V))
    s=np.maximum(np.abs(M).max(1),1e-300); ok=np.abs(np.linalg.det(M/s[:,None,:]))>1e-12; w=np.full((len(T),V),-9.); w[ok]=np.linalg.solve((M/s[:,None,:])[ok],y[ok][...,None])[...,0]; return w.min(1).max()/(1+np.abs(x).max())
while time.time()-t0<75:
    p=int(r.integers(0,3)); law=list(LAWS)[runs%3]; D=data(r,law,p=p,N=6)
    if not len(D[5]): continue
    L=LAWS[law](D[0],*D[1:]); at=np.r_[r.normal(size=p+1),np.exp(r.normal())]; se=cp._Search(L,at,True,10**6,None); f=se.start(); runs+=1
    for lev in range(3 if p<2 else 1):
        best,look=se.settle(f); f=se.cut(look,best)
        if len(f)>3000: break
    T,fin=se.cells.at[f],se.cells.fin[f]
    for _ in range(60):
        x=r.normal(size=p+2)*np.exp(r.normal()*3); x[-1]=abs(x[-1])*(r.random()>.1); m=member(T,fin,x); pts+=1; worst=min(worst,m); missed+=m<-1e-9
print("cover: searches",runs,"points",pts,"missed",missed,"worst least weight",worst)
