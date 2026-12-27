import sys,warnings,numpy as np,surpyval as sp; sys.path.insert(0,"../wt"); from pan0 import visits; warnings.simplefilter("ignore")
from surpyval.multistate import ParametricPanelMultiState as PP
for s,d in ((15,sp.Weibull),(34,sp.LogNormal)):
    t,st,i,A=visits(s); m=PP.fit(t,st,i=i,transitions=A,dist=d); print(s,d.name,m.maximum,np.asarray(m.params),m.standard_errors())
    for h in m.transitions.transitions:
        print(h,m.models[h])
    try: print(m.param_cb((0,1) if s==34 else (1,2),d.param_names[0]))
    except Exception as e: print(type(e).__name__,str(e)[:200])
