import json,sys,warnings,textwrap,numpy as np; warnings.simplefilter("ignore"); from scipy.stats import norm; from surpyval.degradation import DegradationAnalysis as D; from surpyval.degradation import _induced_lr as I
from surpyval.univariate.regression._likelihood_ratio import LikelihoodRegion as LR
src=open("rb/run.py").read().split('if WHAT=="deg":')[1].split("        try: m=")[0].split("for j in range(P,80,Q):\n")[1]; src=textwrap.dedent(src); reg=I.InducedFit.region
def variant(cov,grad):
    def region(self):
        R=reg(self); H=self._hessian(self.theta); e=np.linalg.eigvalsh(H/np.sqrt(np.outer(np.diag(H),np.diag(H)))) ; variant.eig=e; names=R.names; c=None
        try: np.linalg.cholesky(H); c=np.linalg.inv(H)
        except np.linalg.LinAlgError: pass
        variant.edge=c is None
        return LR(self.neg_ll,self.theta,names,[(None,None)]*len(names),set(),c if cov else None,**(dict(neg_ll_grad=self.neg_ll_grad) if grad else {}))
    return region
for key,s in(([7,"quadratic",8,3,.0498,2500.],1),([3,"quadratic",8,3,.1924,2500.],1),([32,"linear",8,12,.1593,900.],0),([31,"quadratic",8,6,.0071,2500.],0),([24,"linear",15,12,.0011,2500.],0),([43,"quadratic",8,6,.002,900.],0)):
    j,age=key[0],key[-1]; ns=dict(np=np,j=j); exec(src,ns); o=[]
    for cov,grad in((0,0),(1,0),(0,1),(1,1)):
        I.InducedFit.region=variant(cov,grad); m=D.fit(ns["t"],ns["y"],ns["i"],threshold=ns["th"],path=ns["path"]); v=np.ravel(m.induced_cb(age,on=("ff","sf")[j%2],alpha_ci=(.05,.2,.01)[j%3],bound=("two-sided","two-sided","lower","upper")[(j//4)%4])); o.append((("cov " if cov else "")+("slope" if grad else ""),round(float(norm.ppf(v[min(s,len(v)-1)])),9)))
    print(key,"on the edge" if variant.edge else "inside","least eigenvalue %.1e"%variant.eig[0],o,flush=True)
