import collections,time
from common import *
from surpyval.recurrent import InflectionS
from surpyval.recurrent.parametric import _inflection_cover as C
from surpyval.utils.recurrent_utils import handle_xicn
rng=np.random.default_rng(401); r=collections.Counter(); t0=time.time()
while time.time()-t0<70:
    s=draw(rng,str(rng.choice(["one","counts","mixed"])))
    if s.N<3: continue
    d=handle_xicn(**s.args()); q,rr,dd=d.to_xrd(); y=np.cumsum(dd/rr); T=q.max(); r["samples"]+=1
    def E(b,e):
        F=-np.expm1(-b*q)/den(q,b,e); a=(F@y)/(F@F); return np.sum((a*F-y)**2),a
    f=lambda u:E(np.exp(np.clip(u[0],-25,15))/T,np.exp(np.clip(u[1],-60,300)))[0]
    best=min((minimize(f,[np.log(b),m],method="Nelder-Mead",options=dict(xatol=1e-9,fatol=1e-14,maxiter=2500)) for b in (.05,1,5,20) for m in (-6,-1,0,2,6,15)),key=lambda z:z.fun)
    with warnings.catch_warnings(record=True) as wn:
        warnings.simplefilter("always")
        try: m=InflectionS.fit(**s.args(),how="MSE")
        except Exception as x: r[type(x).__name__+str(x)[:50]]+=1; continue
    a,b,psi=m.params; F=-np.expm1(-b*q)/den(q,b,1+psi); here=np.sum((a*F-y)**2); S=y@y
    said=any("no closest" in str(z.message) for z in wn); limitlike=np.exp(best.x[0])<1e-4
    if best.fun<here-1e-8*S: r["beaten"+(" said" if said else "")]+=1; print("BEATEN by",(here-best.fun)/S,"said",said,m.params,np.exp(best.x),s.args(),flush=True)
    g,c=C.prove_closest_inflection(InflectionS,d,m.params)
    r["proven" if g is not None else "closer" if c is not None else "open"]+=1
    if g is not None and best.fun<here-2e-7*S: r["FALSE"]+=1; print("FALSE",s.args())
    if g is not None:
        p=m.params*np.exp(rng.normal(0,.05,3)); F=-np.expm1(-p[1]*q)/den(q,p[1],1+p[2]); h2=np.sum((p[0]*F-y)**2)
        if h2>here+1e-6*S:
            r["moved"]+=1; g2,_=C.prove_closest_inflection(InflectionS,d,p)
            if g2 is not None: r["FALSE MOVED"]+=1; print("FALSE MOVED",(h2-here)/S,g2,s.args())
from surpyval.recurrent.parametric._growth_proof import CLOSE_WITHIN
print(dict(r),CLOSE_WITHIN)
