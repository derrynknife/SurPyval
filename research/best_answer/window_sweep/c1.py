import numpy as np,surpyval as sp,warnings
warnings.simplefilter("ignore"); inf=np.inf
print(sp.__version__)
x=np.array([4.,6,7,9,10,12]); c=np.array([0,0,-1,0,1,-1]); tl=np.array([-inf,2,5,-inf,3,8.])
X=np.column_stack([x,x]); X[2,0]=5; X[5,0]=8; C=np.array([0,0,2,0,1,2])
def show(tag,f,H,at):
    """H(x, row) the cumulative hazard at the parameters at"""
    r=[]
    for a,b in((x,c),(X,C)):
        try: m=f(a,b); r.append((np.round(m.params,5).tolist(),round(float(m.neg_ll()),6)))
        except Exception as e: r.append(repr(e)[:150])
    print(tag,"| coded",r[0],"| as intervals",r[1])
sv=[[2.],[],[3.],[],[],[4.]]
show("WeibullServiceAgeing",lambda a,b:sp.WeibullServiceAgeing.fit(a,services=sv,c=b,tl=tl,fixed={"r":0.0} if 0 else None),None,None)
x2=np.array([3.,8,5,9,12,7]); 
for d in ("Weibull","LogNormal"):
    k=x2/x
    show(d+"Equivalence",lambda a,b:getattr(sp,d+"Equivalence").fit(a,sp.SecondaryClock((a.T*k).T if a.ndim==2 else a*k,tl=np.where(np.isfinite(tl),tl*k,tl)),c=b,tl=tl),None,None)
# by hand, services left out: the service fit without services is a Weibull
f=lambda a,b:sp.WeibullServiceAgeing.fit(a,services=[[] for _ in x],c=b,tl=tl)
show("ServiceAgeing, no services",f,None,None); w=sp.Weibull.fit(x,c=c,tl=tl); print("Weibull itself",np.round(w.params,5),round(w.neg_ll(),6))
def nll(a,b,naive):
    H=lambda t:(np.maximum(t,0)/a)**b; e=np.where(np.isfinite(tl),tl,0); v=0
    for i in range(6):
        S=lambda t:np.exp(-H(t))
        p={0:b/a*(x[i]/a)**(b-1)*S(x[i]),1:S(x[i]),-1:(1 if naive else S(e[i]))-S(x[i])}[c[i]]; v-=np.log(p/S(e[i]))
    return v
from scipy.optimize import minimize
for naive in(True,False): r=minimize(lambda p:nll(np.exp(p[0]),np.exp(p[1]),naive),[2.,.5],method="Nelder-Mead",options=dict(xatol=1e-9,fatol=1e-11)); print("by hand, left censored from",("-inf" if naive else "tl"),np.round(np.exp(r.x),5),round(r.fun,6))
# MPS
for tag,kw in(("L",dict(tl=2.)),("R",dict(tr=15.))):
    m=sp.Weibull.fit(x,c=c if tag=="L" else np.array([0,0,1,0,1,0]),how="MPS",**kw); print("MPS",tag,np.round(m.params,5))
