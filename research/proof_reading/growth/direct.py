import sys,collections,time
from common import *
from common import _v
from surpyval.recurrent import InflectionS
from surpyval.recurrent.parametric import _inflection_cover as C
from surpyval.utils.recurrent_utils import handle_xicn
kind,seed,limit=sys.argv[1],int(sys.argv[2]),float(sys.argv[3])
rng=np.random.default_rng(seed); t0=time.time(); r=collections.Counter(); T1=0
while time.time()-t0<limit:
    s=draw(rng,kind)
    if s.N<3: continue
    r["samples"]+=1; T=max(q["end"] for q in s.sys); d=handle_xicn(**s.args())
    try: none=C.no_best_inflection(InflectionS,d)
    except Exception as x: r["ERR "+repr(x)[:60]]+=1; print("ERR",repr(x),s.args()); continue
    starts=[(np.log(b/T),m) for b in (.05,1,5,20) for m in (-6,-1,0,2,6,15)]
    best,at=search(s,starts,T); b,e=np.exp(at[0]),np.exp(at[1])
    from scipy.optimize import minimize_scalar
    H=lambda k:_v(s,(np.log(1e-8/T),np.log(1e-8)+k)); ks=np.linspace(-15,15,301); k0=ks[int(np.argmax([H(k) for k in ks]))]
    lim=-minimize_scalar(lambda k:-H(k),bounds=(k0-.2,k0+.2),method="bounded",options=dict(xatol=1e-10)).fun
    if none:
        r["none"]+=1
        if best>lim+1e-6 or (b*T>1e-3 and best>lim+1e-7): r["FALSE NONE"]+=1; print("FALSE NONE",best-lim,b*T,e,s.args(),flush=True)
    a=s.profile(b,e)[1]; p=np.array([a,b,e-1]); here=s.ll(p)
    if not (np.isfinite(here) and e>1e-9): r["skip"]+=1; continue
    t1=time.time(); g,bt=C.prove_inflection(InflectionS,d,p); T1+=time.time()-t1
    inner=b*T>1e-3 and e<1e12
    r[("inner" if inner else "limit")+(" proven" if g is not None else " better" if bt is not None else " open")]+=1
    if g is not None and none: r["BOTH"]+=1; print("BOTH",s.args(),flush=True)
    if g is not None and not inner: r["PROVEN AT LIMIT"]+=1; print("PROVEN AT LIMIT",g,at,s.args(),flush=True)
    if bt is not None and s.ll(bt)<here+5e-7: r["FALSE BETTER"]+=1; print("FALSE BETTER",s.ll(bt)-here,s.args(),flush=True)
    if inner and g is not None:
        for k in range(2):
            u=rng.normal(size=3)*[.2,.2,.2]; z=1.
            q=lambda z: np.array([a*np.exp(z*u[0]*(k==0)),b*np.exp(z*u[1]),e*np.exp(z*u[2])-1])
            while not here-s.ll(q(z))<4e-6: z*=.8
            sh=here-s.ll(q(z))
            if sh>1.5e-6:
                r["moved"]+=1; g2,_=C.prove_inflection(InflectionS,d,q(z))
                if g2 is not None: r["FALSE PROOF"]+=1; print("FALSE PROOF",sh,g2,s.args(),flush=True)
print(kind,seed,dict(r),"proof mean %.2f s"%(T1/max(1,r["samples"])))
