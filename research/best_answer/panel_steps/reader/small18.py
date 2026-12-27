"""Three to six units, few moves: both regressions and the parametric models.  FIRST LAST OUT"""
import sys,json,time,warnings,signal,numpy as np,surpyval as sp
from surpyval.multistate import ParametricPanelMultiState as PP, ParametricPanelMultiStateRegression as PR, PanelMultiStateRegression as R, PanelMultiState as P
def _l(*a): raise TimeoutError()
signal.signal(signal.SIGALRM,_l); np.seterr(all="ignore"); out=open(sys.argv[3],"w")
def visits(s):
    r=np.random.default_rng([s,6018]); st=[];t=[];i=[]
    for j in range(int(r.integers(3,7))):
        z=0;u=0.
        for _ in range(int(r.integers(2,4))):
            i.append(j);t.append(round(u,2));st.append(z);u+=r.exponential(2)+.1
            z=min(2,z+int(r.random()<.3)) if s%2 else (int(r.choice([0,1,2],p=[.65,.2,.15])) if z==0 else z+int(r.random()<.3) if z==1 else 2)
            if st[-1]==2: break
    return t,st,i,[(0,1),(1,2)] if s%2 else [(0,1),(0,2),(1,2)]
for s in range(int(sys.argv[1]),int(sys.argv[2])):
    t,st,i,A=visits(s); Z=np.array([[float(j%2)] for j in i]); d=[sp.Weibull,sp.LogNormal,sp.Gamma,sp.LogLogistic,sp.Gompertz][s%5]
    J=[("reg",lambda:R.fit(x=t,s=st,i=i,Z=Z,transitions=A)),("panel",lambda:P.fit(t,st,i,transitions=A))]
    if s%3==0: J.append(("par",lambda:PP.fit(t,st,i=i,transitions=A,dist=d)))
    if s%24==0: J.append(("parreg",lambda:PR.fit(x=t,s=st,i=i,Z=Z,transitions=A,model=sp.WeibullPH)))
    for nm,f in J:
        t0=time.time(); signal.alarm(60)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                m=f(); se=m.standard_errors(); o=[m.maximum,m.maximum_gap,float(m.neg_ll()),dict(se=str(se),p=str(np.asarray(m.params).tolist()) if hasattr(m,"params") else repr(m))]
                if nm=="panel": o.append(str(m.maximum_check()))
            except Exception as e: o=[type(e).__name__,str(e)[:300]]
        signal.alarm(0); out.write(json.dumps([s,nm,o,[str(q.message)[:300] for q in w],round(time.time()-t0,2)])+"\n"); out.flush()
