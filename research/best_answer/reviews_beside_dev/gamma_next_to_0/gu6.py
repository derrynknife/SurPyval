"""The direct Gamma beside the package's own functions where rate x age underflows: failures and running units."""
import sys,warnings,collections as C,numpy as np,surpyval as sp; sys.path.insert(0,"rest"); from gu3 import LL; from surpyval.univariate.parametric.fitters.direct_shape import solve,by_a_search; from surpyval import SurpyvalData
warnings.simplefilter("ignore"); print(sp.__file__[:22]); cnt=C.Counter(); far=0; low=0; why=C.Counter()
for i in range(700):
    r=np.random.default_rng([281228,25,i]); m=int(r.choice([3,4,6,10,30])); k=10**r.uniform(-3.2,-1.3); e=np.clip(-r.exponential(1/k/np.log(10),m)+r.uniform(0,200),-300,300); x=10.**e; c=(r.uniform(size=m)<r.choice([0,.2,.5]))*1; n=r.integers(1,4,m) if i%3==0 else np.ones(m,int)
    if (c==0).sum()<2: c[:2]=0
    if i%4==0: x[np.argmin(x)]=1e-300; c[np.argmin(x)]=1
    if len(set(x[c==0]))<2: continue
    d=SurpyvalData(x=x,c=c,n=n); 
    with np.errstate(all="ignore"): s=solve(sp.Gamma,d)
    f=sp.Gamma.fit(x,c=c,n=n); near=lambda p:bool((p[1]*x[c==1]<2.3e-308).any()); K=near(f.params); z,o=np.zeros(m),np.full(m,np.inf)
    v=float(LL(f.params[0],np.log(f.params[1]),np.c_[x,x],c,n,z,o)); off=abs(v-f.log_likelihood)>1e-8*max(1,abs(v))
    cnt["near" if K else "far",f.optimizer=="direct",f.maximum,"VALUE OFF" if off else ""]+=1
    if off and f.maximum=="verified": print("VERIFIED WITH A FALSE VALUE",i,f.log_likelihood,v)
    if s is not None:
        w=float(LL(s.params[0],np.log(s.params[1]),np.c_[x,x],c,n,z,o)); own=-float(sp.Gamma._neg_ll_func(d,*s.params[:2],0.,0.,1.)); far=max(far,abs(s.log_likelihood-w)/max(1,abs(w))); q=abs(own-s.log_likelihood)/max(1,abs(own)); cnt["solver agrees with the family's own" if q<1e-8 else "solver and family differ","near" if near(s.params) else "far"]+=1
        if f.optimizer!="direct": cnt["solver answered, fit searched"]+=1
        with by_a_search(): g=sp.Gamma.fit(x,c=c,n=n)
        low=max(low,float(LL(g.params[0],np.log(g.params[1]),np.c_[x,x],c,n,z,o))-w)
for q in sorted(cnt.items(),key=str): print(q)
print("solver against 40 digits, at most",far,"; the search ends higher by at most",low)
