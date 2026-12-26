"""Theorem 5's second sort of cell, by itself: data whose fit is proven to be the best (Theorem 4). No cell that holds that point may be said to have a slope that is nowhere 0; and a search for "none" may never end in "none"."""
import sys,time,warnings; warnings.simplefilter("ignore"); import numpy as np; np.seterr(all="ignore")
from gen import *; from surpyval.utils import covering_proof as cp
part=int(sys.argv[1]); r=np.random.default_rng([8110,part]); t0=time.time(); C={}; bad=[]
def add(k,v=1): C[k]=C.get(k,0)+v
while time.time()-t0<float(sys.argv[2]):
    law=("cloglog","cloglog","logit","probit")[int(r.integers(4))]; p=int(r.integers(0,2)); D=data(r,law,p=p,N=int(r.integers(3,8)))
    if len(D[5])<2: continue
    L=LAWS[law](D[0],*D[1:]); 
    try: f=cp.cover(L,np.r_[np.zeros(p+1),1.],True,4000)
    except Exception as e: add("error "+type(e).__name__); continue
    if not f.proven: add("not proven"); continue
    add("proven "+law); best=f.at; se=cp._Search(L,best,True,4000,None,True); d=p+2; st=se.cells
    cells=[]
    for _ in range(300):
        fin=r.random(d+1)<r.choice([.5,.8]); fin[0]=True; w=r.dirichlet(np.ones(d+1)); w=np.where(fin,w,w*5); w/=w[fin].sum(); T=r.normal(size=(d+1,d))*np.exp(r.normal(size=(d+1,1))*1.5)
        T[~fin,-1]=np.abs(T[~fin,-1])*(r.random((~fin).sum())<.6); T[fin,-1]=np.abs(T[fin,-1])*(r.random(fin.sum())<.8)
        rest=best-w[1:]@T[1:]; T[0]=rest/w[0]
        if T[0,-1]<0: continue
        ids=[st.point(T[v]) if fin[v] else st.way(tuple(cp.Fraction(float(x)) for x in T[v])) for v in range(d+1)]; cells.append(ids)
    if not cells: continue
    cells=np.array(cells); fin,mg=st.fin[cells],st.mu[cells]; T=st.at[cells]; look=cp._Look(cells,T,fin,mg,mg[...,L.g],T[...,-1]); look.far=np.ones(len(cells)); look.weight=np.where(fin,1/fin.sum(1)[:,None],.5)
    out=se._level(look,np.ones(len(cells),bool)); add("cells with the best point",len(cells)); add("said to have a slope nowhere 0",int(out.sum()))
    if out.any() and len(bad)<3: i=np.flatnonzero(out)[0]; bad.append((law,[v.round(4).tolist() for v in D],best.tolist(),T[i].round(3).tolist(),fin[i].tolist()))
    for th in (best,best+np.r_[r.normal(size=p+1),0]*.3):
        q=cp._Search(L,th,True,1500,None,True); ok,n=q.run(); add("none-searches"); add("ended in NONE",int(ok))
        if ok: bad.append(("NONE",law,[v.round(4).tolist() for v in D],best.tolist()))
print(part,C); [print("  ",b) for b in bad[:4]]
