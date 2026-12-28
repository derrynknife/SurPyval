"""The exact slope of a joint model's bounded function beside differences, on every registered joint model, with a start given and on both edges."""
import warnings,numpy as np; warnings.simplefilter("ignore"); from surpyval.tests.conformance.registry import CASE_BY_NAME as C,fitted; from surpyval.univariate.joint import _bounds
for k in [k for k in C if "Joint" in k and k!="JointFrailty"]:
    m=fitted(C[k]); causes="causes" in k
    for on in(("cif",) if causes else ("sf","ff","Hf")):
        for given in(None,60.):
            asked=[]; old=_bounds.profile_bounds
            def door(region,psi,a,b): asked.append((region,psi)); return np.zeros(2)
            _bounds.profile_bounds=door
            try:
                e=None
                for Z in([.5],[.5,.2],None):
                    try: m.cb([90.,200.],Z,on=on,method="lr",**(dict(mode="a") if causes else {}),**({} if given is None else dict(given=given))); break
                    except Exception as E: e=repr(E)[:100]
            finally: _bounds.profile_bounds=old
            if not asked: print(k,on,given,"none:",e); continue
            w=0.; r=np.random.default_rng(5); nan=0
            for region,psi in asked:
                sd=np.sqrt(np.diag(region.hess_inv)); free=np.isfinite(sd)&(sd>0)
                for away in(0.,.3,1.):
                    at=region.params+np.where(free,away*np.nan_to_num(sd)*r.normal(size=sd.size),0); s=psi.gradient(at)
                    if not np.isfinite(s[free]).all(): nan+=1; continue
                    for j in np.flatnonzero(free):
                        h=1e-3*sd[j]; E=h*np.eye(sd.size)[j]; d=(8*(psi(at+E)-psi(at-E))-(psi(at+2*E)-psi(at-2*E)))/12/h; w=max(w,abs(s[j]-d)*sd[j])
            print(k,on,given,len(asked),"off by at most, in standard errors",w,"no slope",nan,flush=True)
