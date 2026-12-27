"""How often a step gives a value that is not finite, and what the standard errors are then.  Forward and other laws, parametric panels.  FIRST LAST"""
import sys,warnings,signal,numpy as np,surpyval as sp,surpyval.utils.linalg as LA; sys.path.insert(0,"../wt"); from pan0 import visits
from surpyval.multistate import ParametricPanelMultiState as PP, ParametricPanelMultiStateRegression as PR
def _l(*a): raise TimeoutError()
signal.signal(signal.SIGALRM,_l); warnings.simplefilter("ignore"); o=LA.numerical_hessian; hit=[]
def h(f,x,step=None):
    seen=[]
    def g(v): y=f(v); seen.append(y); return y
    H=o(g,x,step); s=np.array(seen); hit.append((int((s==1e300).sum()),int(np.isnan(s).sum()),len(s))); return H
LA.numerical_hessian=h; tot=[0,0,0]
for s in range(int(sys.argv[1]),int(sys.argv[2])):
    t,st,i,A=visits(s)
    if len(t)>=20: continue
    for d in (sp.Weibull,sp.LogNormal,sp.Gamma):
        hit.clear(); signal.alarm(40)
        try: m=PP.fit(t,st,i=i,transitions=A,dist=d)
        except Exception as e: signal.alarm(0); print(s,d.name,type(e).__name__,str(e)[:90]) if not isinstance(e,TimeoutError) else 0; continue
        signal.alarm(0); tot[0]+=1; tot[1]+=any(a for a,_,_ in hit); tot[2]+=any(b for _,b,_ in hit)
        if any(a or b for a,b,_ in hit): print(s,d.name,hit,m.maximum,np.asarray(m.params).tolist() if hasattr(m,"params") else "",str(m.standard_errors()) ,flush=True)
print("fits, with 1e300, with an error",tot)
