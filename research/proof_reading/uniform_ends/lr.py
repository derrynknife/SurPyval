import numpy as np,surpyval as sp,warnings
from scipy.optimize import minimize
warnings.simplefilter("always")
L=dict(x=[3.,5,9,6,12],c=[0,0,0,1,1],lfp=True); M=sp.Uniform.fit(**L); x=np.array(L["x"]); c=np.array(L["c"])
def ll(a,b,p):
    F=np.clip((x-a)/(b-a),0,1); 
    with np.errstate(all="ignore"): return np.where(c==0,np.log(p/(b-a)),np.log(1-p*F)).sum(-1)
P=1/(1+np.r_[0,np.geomspace(1e-9,1e6,4000)])
def prof_b(b): return max(ll(a,b,p) for a in np.r_[3-np.linspace(0,30,121)] for p in P[::8])
def cut(f,lo,hi):
    for _ in range(40):
        m=(lo+hi)/2; lo,hi=(m,hi) if f(m)>-M.neg_ll()-3.841458821/2 else (lo,m)
    return lo
print("b up",M.param_cb("b",method="lr"),"own",cut(prof_b,9,60)); 
A=3-np.r_[0,np.geomspace(1e-3,40,300)]; B=9+np.r_[0,np.geomspace(1e-3,60,300)]
def sf5(s,e):
    best=-9e9
    aa,bb=np.meshgrid(A,B); F5=(5-aa)/(bb-aa); p=(1-s)/F5; ok=(p>0)&(p<=1); aa,bb,p=aa[ok][:,None],bb[ok][:,None],p[ok][:,None]
    return ll(aa,bb,p).max()
print("sf5",M.cb([5.],method="lr"),"own low",cut(lambda s:sf5(-s,0),-.76,-.3)*-1,"own up",cut(lambda s:sf5(s,0),.77,.9999))
print("p",M.param_cb("lfp_p",method="lr"),"a",M.param_cb("a",method="lr"))
