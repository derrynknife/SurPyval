import numpy as np,surpyval as sp
from surpyval.univariate.regression.frailty.frailty_fitter import FrailtyFitter as FF
def cases():
    for s in range(1,9999):
        rng=np.random.default_rng([717,s]); G=int(rng.choice([4,10,25])); m=int(rng.choice([2,3,5])); N=G*m; inv=np.repeat(np.arange(G),m); Z=rng.normal(size=(N,1)); u=rng.gamma(2,.5,G)[inv]; x=10*(rng.exponential(1,N)/u/np.exp(.5*Z[:,0]))**.7+.1; w=rng.choice([1.,3.]); lo=np.floor(x/w)*w; k=['inspected','mixed','looked once','no covariate','failures and running'][int(rng.integers(5))]; c=np.full(N,2); X=np.column_stack([lo,lo+w])
        if k=='mixed': q=rng.random(N)<.4; c=np.where(q,rng.choice([0,1],N),2); X=np.where(q[:,None],x[:,None],X)
        if k=='looked once': c=rng.choice([-1,1],N); X=np.column_stack([lo+w]*2)
        if k=='failures and running': c=(rng.random(N)<.3).astype(int); X=x
        M=[sp.Weibull,sp.Exponential][int(rng.integers(2))]; fam=str(rng.choice(['gamma','lognormal','inverse_gaussian']))
        yield '%d %s %s %s G=%d m=%d'%(s,k,'Weibull' if M is sp.Weibull else 'Exponential',fam,G,m),(lambda M=M,X=X,c=c,Z=(None if k=='no covariate' else Z),inv=inv,fam=fam:FF.create(M,fam).fit(X,c=c,Z=Z,groups=inv)),[lambda m:[np.nan if m.maximum_exists is None else float(m.maximum_exists)],lambda m:[len(str(m.to_dict()))]]
