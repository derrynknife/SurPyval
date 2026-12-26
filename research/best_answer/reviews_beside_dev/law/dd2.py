import copy,warnings,sys,numpy as np,autograd.numpy as anp,surpyval as sp,surpyval,traceback
from surpyval.utils import aliases as A
is_own=getattr(A,'is_own',lambda d:None)
print(surpyval.__file__)
def show(nm,f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: m=f(); print(nm,"->",str(m.maximum),getattr(m,"maximum_exists",None),round(float(m.neg_ll()),4),np.round(m.params,4),"|",[str(q.message)[:170] for q in w if "Deprec" not in str(q.message)][:2])
        except Exception as e: print(nm,"-> REFUSED",type(e).__name__,str(e)[:260])
def changed(base,H,h,called,way):
    F=dict(Hf=H,hf=h,sf=lambda x,*p:anp.exp(-H(x,*p)),ff=lambda x,*p:-anp.expm1(-H(x,*p)),df=lambda x,*p:h(x,*p)*anp.exp(-H(x,*p)),log_sf=lambda x,*p:-H(x,*p),log_ff=lambda x,*p:anp.log(-anp.expm1(-H(x,*p))),log_df=lambda x,*p:anp.log(h(x,*p))-H(x,*p),log_hf=lambda x,*p:anp.log(h(x,*p)))
    if way=="later":
        o=copy.copy(base)
        for k,v in F.items(): setattr(o,k,v)
        o.name=called; return o
    return type("Law",(type(base),),{k:(lambda v:lambda self,x,*p:v(x,*p))(v) for k,v in F.items()})(called)
W=sp.Weibull; r=np.random.default_rng([9600,1])
# 1. a law whose scale saturates: separated data, and a maximum all the same
pen=(lambda x,a,b:(x/a)**b+x*(a/60.)**2/60., lambda x,a,b:b/a*(x/a)**(b-1)+(a/60.)**2/60.)
z=np.r_[np.zeros(12),np.ones(8)]; x=np.r_[8*r.weibull(2,12),np.full(8,20.)]; c=np.r_[np.zeros(12),np.ones(8)].astype(int)
# 2. a shape that has no effect beyond 8: no spike, so the likelihood has an upper limit
sat=lambda b:8*anp.tanh(b/8)
cap=(lambda x,a,b:(x/a)**sat(b), lambda x,a,b:sat(b)/a*(x/a)**(sat(b)-1))
z2=r.normal(size=25); x2=10*r.weibull(2,25)

for called,way in (("Weibull","later"),("Mine","class")):
    L=changed(W,*pen,called,way); print("==",called,way)
    show("separated, alpha alone",lambda:sp.Distributional(L).fit(x,z[:,None],c=c,covariates={"alpha":[0]}))
show("ours",lambda:sp.Distributional(W).fit(x,z[:,None],c=c,covariates={"alpha":[0]}))
from scipy.optimize import minimize
def nll(q):
    a=np.exp(q[0]+q[1]*z); b=np.exp(q[2]); H,h=pen; return -np.sum((c==0)*np.log(h(x,a,b))-H(x,a,b))
b=min((minimize(nll,[2,s0,.5],method="Nelder-Mead",options=dict(maxiter=9000,maxfev=9000,xatol=1e-9,fatol=1e-12)) for s0 in (0,1,2,3)),key=lambda t:t.fun); print("written out",b.fun,b.x,"far out",nll([b.x[0],b.x[1]+5,b.x[2]]))
n=0
for s in range(80):
    r=np.random.default_rng([9601,s]); z2=np.r_[r.normal(size=11)*.2,3.]; x2=10*r.weibull(2,12)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        o=sp.Distributional(W).fit(x2,z2[:,None])
        if o.maximum in("local maximum","no finite maximum"):
            n+=1; K=changed(W,*cap,"Weibull","later"); show(f"{s} ours",lambda:sp.Distributional(W).fit(x2,z2[:,None])); show(f"{s} no spike, called Weibull",lambda:sp.Distributional(K).fit(x2,z2[:,None])); K2=changed(W,*cap,"Mine","class"); show(f"{s} no spike, Mine",lambda:sp.Distributional(K2).fit(x2,z2[:,None]))
            if n==3: break
