"""Clustered standard errors with no more clusters than parameters: do they
say how much the estimate varies? WeibullPH, seed fixed before any result."""
import sys,warnings,numpy as np,surpyval as sp
from scipy.stats import t as T
warnings.simplefilter("ignore"); part=int(sys.argv[1]); reps=int(sys.argv[2]); print(sp.__file__) if part==0 else None
def run(lab,G,extra,fixed,seed,size=60):
    rng=np.random.default_rng([20261228,2500,seed,part]); est=[];se=[];nan=0;pl=[]
    for _ in range(reps):
        g=np.repeat(np.arange(G),size); n=len(g); tr=(rng.random(n)<.5)*1.; X=[tr]+[rng.normal(size=n) for _ in range(extra)]
        slope=rng.normal(0,.5,G)           # the effect differs by clinic, so clustering matters
        eta=.5*tr+slope[g]*tr+(rng.normal(0,.5,G)[g])
        if fixed: X+=[(g==j)*1. for j in range(1,G)]
        x=10*(rng.exponential(size=n)*np.exp(-eta))**(1/1.5)
        try: m=sp.WeibullPH.fit(x,np.column_stack(X)); s=m.robust_standard_errors(g)[2]
        except Exception as e: continue
        est.append(m.params[2]); se.append(s); nan+=np.isnan(s); pl.append(m.standard_errors()[2])
    est,se=np.array(est),np.array(se); k=2+len(X)
    ok=np.abs(est-np.mean(est))<=T.ppf(.975,G-1)*se
    print(f"{lab:34s} clusters {G} parameters {k}: sd of the estimate {est.std():.3f}, clustered se (rms) {np.sqrt(np.nanmean(se**2)) if nan<len(se) else np.nan:.3f}, plain {np.mean(pl):.3f}, covers {ok.mean():.3f}, nan {nan} of {len(se)}")
run("few parameters",6,0,False,1); run("many parameters",6,6,False,2); run("clinic dummies",6,0,True,3); run("few",10,0,False,4); run("many",10,10,False,5); run("clinic dummies",10,0,True,6)
