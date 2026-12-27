import sys,numpy as np,warnings,surpyval as sp
from surpyval.multivariate import CopulaRegression,Clayton
def show(tag,*a,**k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=CopulaRegression.fit(*a,**k); print(tag,"loglik %.6g"%-m.neg_ll(),"label",getattr(m,"maximum",None),"margins",[np.round(v.params,3).tolist() for v in m.margins],"warnings",[str(v.message)[:170] for v in w],flush=True)
        except Exception as e: print(tag,type(e).__name__,str(e)[:200],[str(v.message)[:100] for v in w],flush=True)
rng=np.random.default_rng([289,0]); Z=rng.integers(0,2,75).astype(float)
left=1+.3*np.log(rng.random(60))/(.2*np.exp(.4*Z[:60])); life=np.where(left>0,np.log(np.maximum(left,1e-300))/-.3,np.inf); end=rng.uniform(5,15,60)
late=60+np.log(1-rng.random(15)*(1-np.exp(-1.5)))/-.3; x=np.round(np.r_[np.minimum(life,end),late],3); c=np.r_[life>end,np.zeros(15)].astype(int); tl,tr=np.repeat([0.,60.],[60,15]),np.repeat([np.inf,65.],[60,15])
o=np.r_[np.arange(59,-1,-1),np.arange(74,59,-1)]; t=np.stack([np.c_[tl,tl],np.c_[tr,tr]],axis=2); G=[sp.PH(sp.Gompertz)]*2
for how in ("MLE","IFM"): show("75 units, "+how,np.c_[x,x[o]],Z=[Z[:,None],Z[o][:,None]],c=np.c_[c,c[o]],t=t,copula=Clayton,margins=G,how=how)
# small: 8 pairs from 0, 4 pairs seen only as both failed late
x2=np.array([[1.,2],[2,1],[3,5],[.5,1],[5,3],[1.5,4],[10,10],[10,10],[61,62],[62,61],[63,60.5],[60.5,63]]); c2=np.zeros((12,2),int); c2[6:8]=1; t2=np.zeros((12,2,2)); t2[:8,:,1]=np.inf; t2[8:,:,0]=60; t2[8:,:,1]=65; z=np.tile([0.,1.],6)[:,None]
for how in ("MLE","IFM"): show("12 pairs, "+how,x2,Z=[z,z],c=c2,t=t2,copula=Clayton,margins=G,how=how)
show("12 pairs, Weibull, MLE",x2,Z=[z,z],c=c2,t=t2,copula=Clayton,margins=[sp.WeibullPH]*2)
