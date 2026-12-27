import numpy as np,surpyval as sp,warnings; warnings.simplefilter("ignore"); inf=np.inf
g=np.random.default_rng(1); n=30
x=np.round(8*g.weibull(1.8,n)+1.5,1); c=np.zeros(n,int); c[::3]=1; tr=np.full(n,inf); tr[::3]=np.round(x[::3]*1.6,1)
X=np.column_stack([x,x]); X[::3,1]=tr[::3]; C=np.where(c==1,2,0)
mk=[{0.:2+.3*g.normal(),1.:2+.3*g.normal()} for _ in x]
print("Weibull, coded",np.round(sp.Weibull.fit(x,c=c,tr=tr).params,4),"as intervals",np.round(sp.Weibull.fit(X,c=C,tr=tr).params,4))
from scipy.optimize import minimize
H=lambda t,p:(t/np.exp(p[0]))**np.exp(p[1])
def nll(p,naive):
    S=lambda t:np.where(np.isinf(t),0,np.exp(-H(np.where(np.isinf(t),1,t),p))); f=np.exp(p[1]-p[0])*(x/np.exp(p[0]))**(np.exp(p[1])-1)*S(x); num=np.where(c==0,f,S(x)-(0 if naive else S(tr)))
    return -np.sum(np.log(num/(1-S(tr))))
for nv in(True,False): r=minimize(nll,[2.,.5],args=(nv,),method="Nelder-Mead",options=dict(xatol=1e-9,fatol=1e-11)); print("by hand, running from x to",("inf" if nv else "tr"),np.round(np.exp(r.x),4))
for f in(sp.WeibullJointPH,sp.WeibullJointAFT):
    for how in("two-stage","joint"):
        for t,a,b in(("coded",x,c),("as intervals",X,C)):
            m=f.fit(a,c=b,tr=tr,markers=mk,**({"how":how} if how!="joint" else {})); print(type(f).__name__,how,t,np.round(m.params[-3:],4),round(float(m.neg_ll()),5) if how=="joint" else "",m.maximum,flush=True)
