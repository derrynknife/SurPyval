"""Readings without a maximum (seeds 26, 29 and 62 of posteriors.py): what
fit says, and the posterior by a grid of its own beside fit_bayes."""
import sys,warnings; import numpy as np, surpyval as sp
from scipy.special import gammaln, gammainc
src=open(__file__.replace("no_maximum.py","posteriors.py")).read().split("for s in range(72)")[0]; sys.argv=["x","0"]; exec(src)
warnings.simplefilter("ignore")
for s in (26,29,62):
    x,y,i,Z,kind,rate,b=case(s); u=i.max()+1; Y=y.reshape(u,-1); print("==",s,"dt",np.diff(x.reshape(u,-1)[0]),"dy",np.diff(Y,axis=1).tolist())
    for g in ({},{"gauge":2.,"rounding":"floor"}):
        try: m=GammaProcess.fit(x,y,i,100.,y0=0.,**g); print(" fit",g,m.maximum,m.alpha,m.beta)
        except Exception as e: print(" fit",g,type(e).__name__,str(e)[:150])
    dt=np.diff(x.reshape(u,-1),axis=1).ravel(); dy=np.diff(Y,axis=1).ravel(); z=dy==0; res=dy[~z].min()
    # log posterior in (log alpha, log beta), alpha flat ON THE SCALE that the package has it: try both
    la=np.linspace(-6,40,4601); lb=np.linspace(np.log(b)-5,np.log(b)+7,1201)
    A,B=np.exp(la)[:,None],np.exp(lb)[None,:]; L=np.zeros((la.size,lb.size))
    for t,d,zz in zip(dt,dy,z):
        k=A*t; L+= np.log(np.maximum(gammainc(k,B*res),1e-300)) if zz else k*np.log(B)+(k-1)*np.log(d)-B*d-gammaln(k)
    prior=-(lb-np.log(b))**2/(2*.49)
    for name,jac in (("flat in alpha",la[:,None]),("flat in log alpha",0.)):
        W=L+prior+jac; W=np.exp(W-W.max()); m=W.sum(1)/W.sum(); c=np.cumsum(m); mb=np.cumsum(W.sum(0)/W.sum())
        print("  by grid, beta prior,",name,"alpha",np.exp(np.interp([.025,.975],c,la)),"beta",np.exp(np.interp([.025,.975],mb,lb)),"mass at the edges",m[0],m[-1],W[:,-1].sum()/W.sum())
    pb={"beta":sp.LogNormal.from_params([np.log(b),.7])}
    for pr,nm in ((pb,"beta prior"),(None,"flat")):
        for g in ({},{"gauge":2.,"rounding":"floor"}):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                try: M=GammaProcess.fit_bayes(x,y,i,100.,y0=0.,priors=pr,**g); print("  fit_bayes",nm,g,[np.ravel(M.param_cri(p)) for p in M.parameter_names],"warnings",len(w))
                except Exception as e: print("  fit_bayes",nm,g,str(e)[:140])
