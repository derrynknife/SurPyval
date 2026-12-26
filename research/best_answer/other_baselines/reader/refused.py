"""Refusals that hold with limits too: are they still given?  And the Weibull of
restricted.py by itself: the best likelihood at each shape, coefficient in [-.5,.5]."""
exec(open("../wt/restricted.py").read().split("for D in (sp.W")[0])
from surpyval.univariate.regression._fit_skeleton import LogLinearPhi
def g(D,lim,x,Z,**k):
    f=sp.ProportionalHazardsFitter("limited",D,LogLinearPhi.phi,"mine",phi_bounds=lambda Z:((-lim,lim) if lim else (None,None),)*Z.shape[1],phi_param_map=lambda Z:{f"beta_{i}":i for i in range(Z.shape[1])},phi_init=lambda Z:np.zeros(Z.shape[1]))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=f.fit(np.array(x,float),Z=np.array(Z,float)[:,None],**k); return m.maximum,m.maximum_exists,round(float(m.neg_ll()),5),[str(v.message)[:60] for v in w]
        except Exception as e: return type(e).__name__,str(e)[:90]
z=[0,1]*4; X=[2,3,4,5,6,7,8,9]
S={"own end":dict(x=X,Z=z,tr=[2,9,9,9,9,9,20,20]),"one look":dict(x=[5]*8,Z=z,c=[-1,-1,1,1,-1,1,1,-1]),"two looks":dict(x=[5,5,5,5,8,8,8,8],Z=z,c=[-1,1,1,-1,-1,1,1,-1]),"no failure":dict(x=X,Z=z,c=[1]*8),"one failure":dict(x=X,Z=z,c=[0]+[1]*7),"reproduced":dict(x=[2,4]*4,Z=z),"late":dict(x=X,Z=z,tl=[1.9,2.5,3.9,4.5,5.9,6.5,7.9,8.5]),"windows":dict(x=X,Z=z,tl=[1]*8,tr=[9.5]*8),"certain":dict(x=X,Z=z,c=[-1]*8),"zero inside":dict(x=[1]*4+[9]*4,Z=z,tr=[10]*8)}
for n,k in S.items():
    for D in (sp.Weibull,sp.LogNormal,sp.Gumbel,sp.GumbelLEV,sp.Exponential,sp.Gompertz):
        print(n,D.name,g(D,3.,**k))
