import numpy as np,surpyval as sp,warnings; warnings.simplefilter("ignore"); q=np.random.default_rng(12)
import surpyval.utils.untold as U
for i in range(300):
    k=int(q.choice([5,8,20,60])); xx=q.weibull(2,k)*10+.5; cc=(q.random(k)<.3)*1; cc[:2]=0; ww=np.exp(q.normal(0,q.choice([.3,1,2]),k)); G=q.integers(0,3,k); Z=np.column_stack([q.normal(size=k),np.eye(3)[G][:,1:]]); F=str(q.choice(["WeibullPH","WeibullAFT","LogNormalAFT","ExponentialPH"]))
    size=[int(np.sum(G==j)) for j in range(3)]
    if 1 not in size: continue
    try: M=getattr(sp,F).fit(xx,Z,c=cc,w=ww); C=M.covariance()
    except Exception: continue
    if not np.isnan(C).any():
        one=[int(np.flatnonzero(G==j)[0]) for j in range(3) if size[j]==1]; S=M._untold; print(i,F,k,size,"lone: weight",ww[one]/ww.mean(),"code",cc[one],M.params.round(2),M.maximum)
        if S: u=S[0]; print("   shares",(np.abs(u.ways)/np.sqrt(np.diag(u.bread))[:,None]).round(3).tolist())
        print("   se",np.sqrt(np.diag(C)).round(3), "without weights",sp.__dict__[F].fit(xx,Z,c=cc).standard_errors().round(3) if F in sp.__dict__ else getattr(sp,F).fit(xx,Z,c=cc).standard_errors().round(3))
