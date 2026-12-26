"""What the author left out: Efron, ties, strata, two random effects, late by groups; and after each fit SE, Wald, LR, curves, save and load, printout."""
import sys,json,time,warnings,numpy as np,pickle
from common import frail_sample; from surpyval import CoxFrailty,CoxMixedEffects,Weibull,Exponential,Gamma; from surpyval.univariate.regression.frailty import Frailty
from surpyval.univariate.competing_risks import CompetingRisksFrailty
f=open(sys.argv[2],"w"); part=int(sys.argv[3])
def grab(call):
    t=time.perf_counter()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: v=call(); v=v if isinstance(v,(str,dict)) else np.round(np.asarray(v,float),9).ravel().tolist(); e=None
        except Exception as x: v=None; e=type(x).__name__+": "+str(x)[:250]
    return dict(v=v,e=e,w=[str(q.message)[:200] for q in w],sec=time.perf_counter()-t)
for s in range(2000,2000+int(sys.argv[1])):
    if s%2!=part: continue
    r,G,g,N,Z,x,c=frail_sample(s)
    if Z is None: Z=r.normal(size=(N,1))
    if s%3==0: x=np.ceil(x)
    st=r.integers(0,2,N); g2=r.integers(0,4,N); n=r.integers(1,3,N); tl=x*r.uniform(0,.7,N); k=dict(Z=Z,c=c,groups=g)
    ev=[None if q else "ab"[int(j)] for q,j in zip(c,r.integers(0,2,N))]
    M={"cox gamma efron":lambda:CoxFrailty.fit(x,**k),"cox lognormal efron n":lambda:CoxFrailty.fit(x,n=n,family="lognormal",**k),
       "me strata":lambda:CoxMixedEffects.fit(x,strata=st,**k),"me two":lambda:CoxMixedEffects.fit(x,Z=Z,c=c,random_effects={"a":g,"b":g2}),"me late":lambda:CoxMixedEffects.fit(x,tl=tl,**k),
       "W late groups":lambda:Frailty(Weibull).fit(x,tl=tl,entry_selects="groups",**k),"W gamma":lambda:Frailty(Weibull).fit(x,**k),"W lognormal":lambda:Frailty(Weibull,family="lognormal").fit(x,**k),"W ps":lambda:Frailty(Weibull,family="positive_stable").fit(x,**k),
       "cox ig":lambda:CoxFrailty.fit(x,family="inverse_gaussian",tie_method="breslow",**k),"cr":lambda:CompetingRisksFrailty.fit(x,Z,ev,groups=g)}
    for name,call in M.items():
        box={}
        def go():
            box["m"]=m=call(); return [m._neg_ll]
        R=dict(s=s,name=name,G=G,fit=grab(go)); m=box.get("m")
        if m is not None:
            R["max"]=m.maximum; R["gap"]=getattr(m,"maximum_gap",None); th=getattr(m,"theta",getattr(m,"_psi",None)); R["th"]=np.ravel(np.asarray(th,float)).tolist()
            R["se"]=grab(lambda:m.standard_errors())
            nm="coef_0"
            R["lr"]=grab(lambda:m.param_cb(nm if name!="cr" else "a: coef_0",method="lr"))
            R["wald"]=grab(lambda:m.param_cb(nm if name!="cr" else "a: coef_0"))
            if name.startswith("me"): R["vcb"]=grab(lambda:m.variance_cb().select_dtypes("number").to_numpy())
            else: R["thlr"]=grab(lambda:m.param_cb("theta",method="lr"))
            R["rep"]=grab(lambda:repr(m))
            def back():
                d=json.loads(json.dumps(m.to_dict())); q=type(m).from_dict(d); assert q.maximum==m.maximum and getattr(q,"maximum_gap",None)==getattr(m,"maximum_gap",None); q2=pickle.loads(pickle.dumps(m)); assert q2.maximum==m.maximum; return [q._neg_ll-m._neg_ll]
            R["save"]=grab(back)
        f.write(json.dumps(R)+"\n"); f.flush()
