import numpy as np,warnings,copy,surpyval as sp
from unittest import mock
r=np.random.default_rng(8931); g=np.repeat(np.arange(8),6); u=np.exp(r.normal(size=8)*1.2)[g]; x=np.round(10*(r.exponential(1,48)/u)**.7+.1,2); e=np.array(["a","b"]*24,dtype=object); Z=r.normal(size=(48,1))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    M={"CRFrailty":sp.CompetingRisksFrailty.fit(x,Z=Z,e=e,groups=g),"PCR":sp.ParametricCompetingRisks.fit(x,e=e),"PCRReg":sp.ParametricCompetingRisksRegression.fit(x,Z,e)}
for k,m in M.items():
    p=isinstance(getattr(type(m),"maximum",None),property)
    ctx=mock.patch.object(type(m),"maximum","unverified") if p else mock.patch.object(m,"maximum","unverified")
    with ctx:
        for nm in ("covariance","standard_errors","summary"):
            if not hasattr(m,nm): continue
            with warnings.catch_warnings(record=True) as W: warnings.simplefilter("always"); getattr(m,nm)()
            print(k,getattr(m,"theta",""),nm,sum("not at a maximum" in str(w.message) for w in W),{w.filename.split("/")[-1] for w in W})
