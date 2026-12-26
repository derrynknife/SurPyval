import collections,time
from common import *
from surpyval.recurrent import InflectionS
from surpyval.recurrent.parametric import _inflection_cover as C
from surpyval.recurrent.parametric._shape_cover import watch_of
from surpyval.utils.recurrent_utils import handle_xicn
rng=np.random.default_rng(301); r=collections.Counter(); t0=time.time(); w={"steep":np.inf,"cell":np.inf,"tail":np.inf,"swing":0.,"falls":0}
while time.time()-t0<55:
    s=draw(rng,str(rng.choice(["one","counts","mixed","late"])))
    if s.N<3: continue
    d=handle_xicn(**s.args()); base,watch,own,first,likely=C._setup(InflectionS,d); T=watch.last; r["samples"]+=1
    K=sum(gammaln(n+1) for q in s.sys for *_,n in q.get("counts",[]))
    # the likelihood of the cover against mine, up to one constant
    def mine(b,e): return s.profile(b/T,e)[0]
    off=None
    with np.errstate(all="ignore"):
        for _ in range(12):
            b=np.exp(rng.uniform(-4,4)); e=np.exp(rng.uniform(-3,8)); chart,z=C._place(b,e-1,first)
            v=float(likely[chart].value(z[None])[0]); m=mine(b,e)
            if not (np.isfinite(v) and np.isfinite(m)) or m<-600: continue
            off=v-m if off is None else off
            if abs(v-m-off)>1e-7*(1+abs(v)): r["value off"]+=1; print("VALUE",v-m,off,b,e,first,chart)
        if off is None: continue
        for B in (4.,30.):
            top=C.steep(own,B)
            for _ in range(25):
                b=B*np.exp(rng.exponential(.5)); e=np.exp(rng.choice([rng.uniform(-8,3),b*rng.uniform(0,1.3)]))
                m=mine(b,e)+off
                if np.isfinite(m): w["steep"]=min(w["steep"],top-m); r["steep"]+=1
                if m>top+1e-7: r["STEEP FALSE"]+=1; print("STEEP",top,m,b,e,s.args())
        if first==0 and (watch.x.size or np.any(watch.low>0)):
            for sg in (4.,100.):
                be=25.; top=C.early_tail(watch,sg,be)
                z=np.column_stack([rng.uniform(0,be,60),sg*np.exp(rng.exponential(1,60))]); v=likely[C.Early].value(z); v=v[np.isfinite(v)]
                if v.size: w["tail"]=min(w["tail"],float(np.min(top-v)));r["tail"]+=v.size
                if np.any(v>top+1e-7): r["TAIL FALSE"]+=1; print("TAIL",top,v.max(),s.args())
        for chart in (C.Late,C.Early):
            sc=10.0**rng.uniform(-3,1,(60,1,1)); cen=np.abs(rng.normal(size=(60,1,2)))*10.0**rng.uniform(-2,1.3,(60,1,1))
            cells=np.abs(cen+sc*rng.normal(size=(60,3,2)))
            top=likely[chart].ceilings(cells)[0]
            for _ in range(6):
                mix=rng.dirichlet([.4]*3,60); z=np.einsum("ki,kij->kj",mix,cells); v=likely[chart].value(z); ok=np.isfinite(v)&np.isfinite(top)
                r["cells"]+=int(ok.sum()); bad=v[ok]>top[ok]+1e-8*(1+abs(v[ok])); 
                w["cell"]=min(w["cell"],float(np.min((top-v)[ok],initial=np.inf)))
                if bad.any(): r["CELL FALSE"]+=int(bad.sum()); print("CELL",chart,(v-top)[ok][bad].max(),s.args())
        # falls: the likelihood lower than at beta = 0
        hi=np.array([10.0**rng.uniform(-4,0.5),10.0**rng.uniform(-2,2)]); 
        for lo in (0.,.5):
            c=np.array([[[0,hi[1]*lo],[hi[0],hi[1]*lo],[hi[0],hi[1]]]])
            if first>0 and hi[1]>1/first: continue
            if likely[C.Early].falls(c)[0]:
                r["falls"]+=1; sg=rng.uniform(hi[1]*lo,hi[1],20); be=np.sort(rng.uniform(0,hi[0],(20,6)),axis=1)
                v=np.array([likely[C.Early].value(np.column_stack([be[k],np.full(6,sg[k])])) for k in range(20)])
                if np.any(np.diff(v,axis=1)>1e-9*(1+abs(v[:,1:]))): r["FALLS FALSE"]+=1; print("FALLS",np.diff(v,axis=1).max(),s.args())
print(dict(r),w)
