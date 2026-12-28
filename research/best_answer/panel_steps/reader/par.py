"""Parametric panel fits on small samples: label, height, parameters, seconds.  FIRST LAST OUT"""
import sys,json,time,warnings,signal,numpy as np,pandas as pd,surpyval as sp
from surpyval.multistate import ParametricPanelMultiState as PP, ParametricPanelMultiStateRegression as PR
def _l(*a): raise TimeoutError()
signal.signal(signal.SIGALRM,_l); np.seterr(all="ignore"); out=open(sys.argv[3],"w")
def visits(s):
    r=np.random.default_rng([s,7118]); st=[];t=[];i=[]; k=int(r.integers(0,4)); U=int(r.choice([3,5,8,16,30],p=[.25,.3,.2,.15,.1])); grid=r.random()<.4
    A=[[(0,1),(1,2)],[(0,1),(1,0),(0,2),(1,2)],[(0,1),(0,2),(1,2)],[(0,1),(1,0)]][k]
    for j in range(U):
        z=0;u=0.; 
        for _ in range(int(r.integers(2,6))):
            i.append(j);t.append(round(u,2));st.append(z)
            if z==2: break
            d=1.5 if grid else r.exponential(2)+.1; u+=d
            for _ in range(2):
                opt=[b for a,b in A if a==z]
                if opt and r.random()<.3: z=int(r.choice(opt))
    return t,st,i,A,k,U
for s in range(int(sys.argv[1]),int(sys.argv[2])):
    t,st,i,A,k,U=visits(s); d=[sp.Weibull,sp.LogNormal,sp.Weibull,sp.Gamma,sp.LogLogistic,sp.Gompertz][s%6]; clock="reset" if s%7==3 else "forward"; reg=s%5==4
    t0=time.time(); signal.alarm(240)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            if reg: m=PR.fit(x=t,Z=pd.DataFrame({"z":[float(j%2) for j in i]}) if 0 else np.array([[float(j%2)] for j in i]),s=st,i=i,transitions=A,model=sp.WeibullPH if s%2 else sp.WeibullAFT,clock=clock)
            else: m=PP.fit(t,st,i=i,transitions=A,dist=d,clock=clock)
            o=[m.maximum,float(m.neg_ll()),[np.asarray(m.models[tuple(a)].params,float).tolist() for a in A]]
        except Exception as e: o=[type(e).__name__,str(e)[:250]]
    signal.alarm(0); print(json.dumps([s,k,U,"reg" if reg else d.name,clock,o,[str(q.message)[:160] for q in w],round(time.time()-t0,2)]),file=out,flush=True)
