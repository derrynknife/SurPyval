"""Cells that hold the best point (proven by the cover itself), with a direction in b: does the slope test say that no slope there is 0?"""
import sys,time,warnings; warnings.simplefilter("ignore"); import numpy as np; np.seterr(all="ignore")
from gen import *; from surpyval.utils import covering_proof as cp
r=np.random.default_rng(8120); hits=0; n=0; ex=[]; crash=[]; t0=time.time(); end=0
while time.time()-t0<100:
    N=int(r.integers(3,8)); X=np.ones((N,1)); s=np.sort(r.uniform(.05,1,N)); inf=np.inf; l=np.where(r.random(N)<.3,s*r.uniform(0,.5,N),-inf); run=r.random(N)<.2; e=np.where(run,inf,s); R=np.full(N,inf)
    L=LAWS["cloglog"](X,l,s,e,R,np.ones(N)); 
    try: f=cp.cover(L,[0.,2.],True,4000)
    except np.linalg.LinAlgError: crash.append((s.tolist(),l.tolist(),run.tolist())); continue
    if not f.proven: continue
    n+=1; th=f.at; se=cp._Search(L,th,True,4000,None,True); st=se.cells; F=cp.Fraction
    any_=False
    for eps in (.01,.05,.2):
        for dk in (0.,-.3,.3):
            ids=[st.point(th+np.array([-eps,-eps])),st.point(th+np.array([eps,-eps])),st.way((F(dk),F(1)))]; T=st.at[ids]
            # th inside? th = mix of points + t*direction
            w=np.linalg.solve(np.c_[T.T@np.eye(3)].reshape(2,3)[:, :].tolist()+[[1,1,0]],np.r_[th,1]) 
            if w.min()<0: continue
            c=np.array([ids]); fin,mg=st.fin[c],st.mu[c]; T=st.at[c]; look=cp._Look(c,T,fin,mg,mg[...,L.g],T[...,-1]); look.far=np.ones(1); look.weight=np.array([[.4,.4,.5]])
            if se._level(look,np.ones(1,bool))[0]:
                any_=True; ex.append((s.round(3).tolist(),l.round(3).tolist(),run.tolist(),th.tolist(),eps,dk,L.gradient(th).tolist()))
    hits+=any_
    try: q=cp._Search(L,th+np.array([.4,0.]),True,6000,None,True); ok,_=q.run(); end+=ok
    except np.linalg.LinAlgError: crash.append((s.tolist(),l.tolist(),run.tolist()))
print("samples with a proven best point",n,"with a cell round it said to have a slope nowhere 0:",hits,"| none-searches that ended in NONE",end); [print(x) for x in ex[:3]]

print("crashes",len(crash)); print(crash[:2])
