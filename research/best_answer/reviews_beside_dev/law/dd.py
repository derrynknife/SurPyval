import copy,warnings,sys,numpy as np,autograd.numpy as anp,surpyval as sp,surpyval,traceback
from surpyval.utils import aliases as A
from surpyval.utils.aliases import is_own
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
for called,way in (("Weibull","later"),("Mine","later"),("Mine","class"),("Weibull","class")):
    L=changed(W,*pen,called,way); print("==",called,way,"own",is_own(L),"canonical",A.canonical_name(L),"family",A.family_name(L))
    show("separated, a maximum all the same",lambda:sp.Distributional(L,on={"alpha":[0],"beta":[]} if 0 else None).fit(x,z[:,None],c=c) if 0 else sp.Distributional(L).fit(x,z[:,None],c=c))
    show("AFT of it",lambda:sp.AFT(L).fit(x,Z=z[:,None],c=c))
    K=changed(W,*cap,called,way); show("no spike",lambda:sp.Distributional(K).fit(x2,z2[:,None]))
    for b in (sp.MixtureCure,sp.PromotionTimeCure,sp.ZeroInflated): show(b.__name__,lambda:b(K).fit(x2,z2[:,None]))
show("ours, no spike data",lambda:sp.Distributional(W).fit(x2,z2[:,None])); show("ours, separated",lambda:sp.Distributional(W).fit(x,z[:,None],c=c))
