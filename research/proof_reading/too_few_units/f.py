import numpy as np,surpyval as sp,warnings; warnings.simplefilter("ignore")
from surpyval.utils import weights as W
import surpyval.utils.weights as WW
keep=W.parameters_untold; k2=W.units_too_few
def spy(b,s,n,w,back=None):
    free=np.any(b!=0,axis=0); q,root=W._in_standard_errors(b,s,free); e=q*(np.sqrt(np.asarray(n,float))*w)[:,None]; _,t,V=np.linalg.svd(e,full_matrices=False); mv=(root@V.T); mv=(back@mv if back is not None else mv); er=b if back is None else back@b@back.T
    print("   told",["%.1e"%z for z in t],"limit %.0e"%W._nothing((n*w)@q),"moves/se",np.round(np.abs(mv[:,-1])/np.sqrt(np.diag(er)),5)); return keep(b,s,n,w,back)
def s2(b,s,n,w,r):
    free=np.any(b!=0,axis=0); q,root=W._in_standard_errors(b,s,free); print("   all told",["%.1e"%z for z in np.linalg.svd(q*(np.sqrt(np.asarray(n,float))*w)[:,None],compute_uv=False)],"off",np.abs((n*w)@q).max(), "unit 0",np.abs(q[np.argmin(np.abs(q).sum(1))]).max()); return k2(b,s,n,w,r)
W.parameters_untold=spy; W.units_too_few=s2
r=np.random.default_rng(4); N=400; x=r.weibull(2,N)*10; c=(r.random(N)<.3)*1; c[0]=0; w=r.gamma(3,1,N); g=r.normal(size=N); s=r.integers(0,4,N); s2_=r.integers(1,4,N); s2_[0]=0; Z=np.column_stack([g,np.eye(4)[s2_][:,1:]])
for F in("WeibullPO","NormalPO","LogisticAFT","WeibullPH"):
    m=getattr(sp,F).fit(x,Z,c=c,w=w); print(F,m.params.round(3),m.maximum); print("  ",m.standard_errors().round(3),m._untold)
    own=np.column_stack([g,np.eye(4)[s2_][:,2:],s2_==0]).astype(float); m2=getattr(sp,F).fit(x,own,c=c,w=w); print("  same, another reference",(m2.neg_ll()-m.neg_ll()),m2.standard_errors().round(3),m2._untold)
