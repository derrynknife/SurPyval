import pickle,collections,sys
from common import *
S,A=pickle.load(open(sys.argv[1],"rb")); _,B=pickle.load(open(sys.argv[2],"rb")); r=collections.Counter(); tm=collections.defaultdict(lambda:[0,0,0])
from surpyval.utils.recurrent_utils import handle_xicn
def score(s,how,p):
    if p is None: return None
    if how=="MLE": return s.ll(p)
    if how=="MSE":
        q,rr,dd=handle_xicn(**s.args()).to_xrd(); y=np.cumsum(dd/rr); a,b,psi=p
        return -np.sum((a*-np.expm1(-b*q)/den(q,b,1+psi)-y)**2)/(y@y)
    return p[-1]
for a,b in zip(A,B):
    k,how=a[:2]; tm[how][0]+=a[5]; tm[how][1]+=b[5]; tm[how][2]+=1; x,y=score(S[k],how,a[2]),score(S[k],how,b[2])
    if (x is None)!=(y is None): r[how," only dev fits" if y is None else " only branch fits"]+=1; print(k,how,"dev",a[3][:70],"| branch",b[3][:70]); continue
    if x is None: r[how,"both refuse"]+=1; continue
    tol=1e-7*(1+abs(x)) if how!="MSE" else 1e-9
    r[how,"same" if abs(x-y)<=tol else "better" if y>x else "WORSE"]+=1
    if y<x-tol: print("WORSE",k,how,x,y,a[2],b[2],a[3],b[3])
    if a[4]!=b[4]: print("warnings",k,how,"dev",a[4],"| branch",b[4], "gain",y-x)
print(dict(r)); print({h:"dev %.0f ms, branch %.0f ms"%(1e3*v[0]/v[2],1e3*v[1]/v[2]) for h,v in tm.items()})
