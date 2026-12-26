"""The likelihood of a fit whose shape is near 0, by adaptive quadrature in the log of the age."""
import sys; from claims import *
from scipy.integrate import quad
for s in (39,109,47,67,9):
    r,lo,hi,c=sample(s); cc=np.where(c<0,1,np.where(lo<hi,2,0)); e=np.array(["ab"[i] if i>=0 else None for i in c],object)
    m=sp.ParametricCompetingRisks.fit(np.c_[lo,hi],e,c=cc,dist=sp.Weibull); p=[m.models[d].params for d in "ab"]
    tot=0
    H=lambda k,y:np.exp(p[k][1]*(y-np.log(p[k][0])))
    for l,h,k in zip(lo,hi,c):
        if k<0: tot-=H(0,np.log(l))+H(1,np.log(l)); continue
        g=lambda y:p[k][1]*H(k,y)*np.exp(-H(0,y)-H(1,y))
        if l==h: tot+=np.log(g(np.log(l)))-np.log(l); continue
        # in u = H_k's log: pieces of one unit of the law's own scale
        a=np.log(l) if l>0 else np.log(p[k][0])-45/p[k][1]; b=np.log(h); q=0; 
        cut=np.unique(np.clip(np.r_[a,b,[np.log(p[i][0])+np.arange(-45,5,.5)/p[i][1] for i in (0,1)][0],np.log(p[1][0])+np.arange(-45,5,.5)/p[1][1]],a,b))
        for u,v in zip(cut,cut[1:]): q+=quad(g,u,v,epsabs=0,epsrel=1e-11)[0]
        tot+=np.log(q)
    print(s,m.maximum,"params",[v.round(5).tolist() for v in p],"model",-m.neg_ll(),"quad",tot,"mine",loglik([-p[0][1]*np.log(p[0][0]),p[0][1],-p[1][1]*np.log(p[1][0]),p[1][1]],["sev","sev"],np.log(lo),np.log(hi),c,np.ones(len(c)))[0]-np.log(lo[(lo==hi)&(c>=0)]).sum(),flush=True)
