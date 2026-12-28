"""Data where the likelihood at the unweighted answer is the same with the
weights: two or more failures alike far from their middle, weights moved
between them. By five families; beside a search. And the value of gap/scale."""
import warnings,numpy as np,surpyval as sp,collections
warnings.simplefilter("ignore"); print(sp.__file__)
rng=np.random.default_rng(11); c=collections.Counter()
for k in range(150):
    mid=round(float(rng.uniform(4,20)),2); d=round(float(rng.uniform(.1,mid/3)),2); w1=float(rng.integers(1,6)); w2=float(rng.integers(1,6)); wr=float(rng.integers(1,6))
    n=1
    x=np.array([mid*.02,mid-d,mid+d]); 
    for f in("Normal","LogNormal"):
        y=np.exp(x/5) if f=="LogNormal" else x
        W=np.array([(w1+w2)/2,w1,w2]) if k%2 else np.array([wr,w1,w2])
        for zi in((False,True) if f=="LogNormal" else(False,)):
            xx,cc,ww=(np.r_[y,0],[1,0,0,0],np.r_[W,(w1+w2)/2]) if zi else(y,[1,0,0],W)
            M=getattr(sp,f).fit(xx,c=cc,w=ww,zi=zi); s=x if f=="Normal" else x/5
            mu=(w1*s[1]+w2*s[2])/(w1+w2); sd=np.sqrt((w1*(s[1]-mu)**2+w2*(s[2]-mu)**2)/(w1+w2))
            ok=abs(M.params[0]-mu)<1e-3*sd and abs(M.params[1]/sd-1)<1e-3
            c[(f,zi,"apart" if w1!=w2 or np.ptp(ww)>0 else "alike",str(M.maximum),M.optimizer=="direct","right" if ok else "WRONG")]+=1
print(dict(c))
