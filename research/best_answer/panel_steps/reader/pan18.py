"""Every multi-state panel fit on small samples: label, height, parameters, standard errors, messages, check.  FIRST LAST OUT"""
import sys,json,time,warnings,signal,numpy as np,surpyval as sp; sys.path.insert(0,"../wt"); from pan0 import visits
from surpyval.multistate import ParametricPanelMultiState as PP, ParametricPanelMultiStateRegression as PR, PanelMultiState as P, PanelMultiStateRegression as R
def _l(*a): raise TimeoutError()
signal.signal(signal.SIGALRM,_l); np.seterr(all="ignore"); out=open(sys.argv[3],"w")
def arr(m):
    o={}
    for a in("params","cov","covariance","parameter_cov"):
        v=getattr(m,a,None)
        if v is not None:
            try: o[a]=np.asarray(v,float).ravel().tolist()
            except Exception: o[a]=repr(v)[:2000]
    for a in("standard_errors","summary"):
        v=getattr(m,a,None)
        if callable(v):
            try: o[a]=str(v())
            except Exception as e: o[a]=type(e).__name__+str(e)[:100]
    return o
for s in range(int(sys.argv[1]),int(sys.argv[2])):
    t,st,i,A=visits(s); Z=np.array([[float(j%2)] for j in i]); 
    d=[sp.Weibull,sp.LogNormal,sp.Gamma,sp.Exponential,sp.LogLogistic,sp.Gompertz][s%6]; rd=[sp.WeibullPH,sp.ExponentialPH,sp.WeibullAFT][s%3]
    J=[("panel",lambda:P.fit(t,st,i,transitions=A)),("reg",lambda:R.fit(x=t,s=st,i=i,Z=Z,transitions=A))]
    if len(t)<45: J.append(("par",lambda:PP.fit(t,st,i=i,transitions=A,dist=d)))
    if s%4==0 and len(t)<16: J.append(("parreg",lambda:PR.fit(x=t,s=st,i=i,Z=Z,transitions=A,dist=rd)))
    for nm,f in J:
        t0=time.time(); signal.alarm(60)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                m=f(); o=[m.maximum,m.maximum_gap,float(m.neg_ll()),arr(m)]
                if nm=="panel":
                    try: o.append(str(m.maximum_check()))
                    except Exception as e: o.append(type(e).__name__+str(e)[:200])
            except Exception as e: o=[type(e).__name__,str(e)[:300]]
        signal.alarm(0); out.write(json.dumps([s,nm,o,[str(q.message)[:300] for q in w],round(time.time()-t0,2)])+"\n"); out.flush()
