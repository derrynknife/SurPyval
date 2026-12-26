import numpy as np, warnings
from surpyval.recurrent import InflectionS
from surpyval.recurrent.parametric._inflection_cover import *
from surpyval.recurrent.parametric import _inflection_cover as I
from surpyval.utils.recurrent_utils import handle_xicn
edges=np.linspace(0,1,9)*64.
def case(sig,push,N):
    F=lambda t:t/(1+sig*t/64.)
    q=np.diff(F(edges)); q/=q.sum(); m=0.5*(edges[1:]+edges[:-1])/64
    # move away from the model's side: more late and early, less in the middle
    b=1e-3; 
    n=np.round(N*q*(1+push*np.array([1,-1,-1,-.5,0,.5,1,1.]))).astype(int)
    xl,xr=edges[:-1],edges[1:]
    return handle_xicn(np.column_stack([xl,xr]),c=np.full(8,2),n=n,as_recurrent_data=True) , n
import sys
for sig in np.exp(np.array([0.03125,1.03125+.0,1.28125])):
  for push in (0.003,.01):
    try: data,n=case(sig,push,10**6)
    except Exception as ex: print("data",repr(ex)[:300]); sys.exit()
    setup=I._setup(InflectionS,data); w,first,lik=setup[1],setup[3],setup[4]
    s=np.exp(np.linspace(-3,4,200001)); v=np.concatenate([lik[I.Early].value(np.column_stack([0*k,k])) for k in np.array_split(s,40)]); j=v.argmax()
    slope=lik[I.Early].value(np.array([[1e-4,s[j]],[1e-3,s[j]],[1e-2,s[j]]]))-v[j]
    bb=2*np.sqrt(1e-7)/w.last; b1=bb*w.last/2; psi=(b1-s[j])/(b1+s[j])
    print("sigma",sig,"best at the edge",s[j],"P in beta from it",slope,"exists says",best_inflection_exists(InflectionS,data,[n.sum(),bb,psi]),"no best says",no_best_inflection(InflectionS,data,20000))
