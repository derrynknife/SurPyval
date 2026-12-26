import sys,collections,time
from common import *
from common import _v
from surpyval.recurrent import InflectionS
from surpyval.recurrent.parametric import _inflection_cover as C
from surpyval.utils.recurrent_utils import handle_xicn
from surpyval.utils.no_maximum import NoFiniteMaximumError
kind,seed,limit=sys.argv[1],int(sys.argv[2]),float(sys.argv[3])
rng=np.random.default_rng(seed); t0=time.time(); r=collections.Counter(); worst=0
while time.time()-t0<limit:
    s=draw(rng,kind)
    if s.N<3: continue
    r["samples"]+=1; T=max(q["end"] for q in s.sys)
    starts=[(np.log(b/T),m) for b in (.05,1,5,20) for m in (-6,-1,0,2,6,15)]
    best,at=search(s,starts,T)
    try: m=InflectionS.fit(**s.args())
    except NoFiniteMaximumError as e:
        r["refused"]+=1
        # none: the search must have run off (b->0, or psi->inf, or psi->-1)
        b,psi=np.exp(at[0])*T,at[1]
        if b>1e-3 and psi<30 and b<1e4:
            # an interior place at least as high as every limit looked at?
            tiny=max(_v(s,(np.log(z/T),p)) for z in np.geomspace(1e-6,1e-2,5) for p in np.r_[np.log(z)+np.linspace(-8,8,33),0,1])
            from scipy.optimize import minimize_scalar
            big=max([_v(s,(np.log(z/T),280)) for z in np.geomspace(1e-3,60,40)]+[-minimize_scalar(lambda l:-_v(s,(l,280)),bracket=(at[0]+d,at[0]+d+.1)).fun for d in (-.5,0,.3)])
            low=minimize(lambda k:-_v(s,(np.log(1e-7/T),np.log(1e-7)+k[0])),[0.],method="Nelder-Mead"); tiny=max(tiny,-low.fun,*[_v(s,(np.log(1e-7/T),np.log(1e-7)+k)) for k in np.linspace(-15,15,121)])
            if best>max(tiny,big)+1e-7: print("REFUSED BUT",best,tiny,big,b,psi,s.args(),flush=True); r["bad refusal"]+=1
        continue
    except ValueError as e: r["other "+str(e)[:40]]+=1; continue
    here=s.ll(m.params); r[m.maximum]+=1
    if abs(here+m.neg_ll())>1e-6*(1+abs(here)): r["ll"]+=1;print("LL differs",here,-m.neg_ll(),s.args()); r["ll differs"]+=1
    if best>here+1.2e-6:
        r["beaten "+m.maximum]+=1
        if m.maximum!="no finite maximum": print("BEATEN",m.maximum,m.maximum_gap,best-here,m.params,np.exp(at[0]),at[1],s.args(),flush=True)
    if m.maximum=="verified":
        d=handle_xicn(**s.args())
        for k in range(3):
            step=np.r_[rng.normal(),rng.normal(),rng.normal()]*[.1,.1,.1*(1+m.params[2])]*[m.params[0],m.params[1],1]
            z=1.
            while here-s.ll(m.params+z*step)>1e-5 or not np.isfinite(s.ll(m.params+z*step)): z*=.7
            p=m.params+z*step; short=here-s.ll(p)
            if short>1.5e-6:
                r["moved"]+=1; g,b=C.prove_inflection(InflectionS,d,p)
                if g is not None: print("FALSE PROOF",short,g,s.args(),flush=True); r["false"]+=1
print(kind,seed,dict(r))
