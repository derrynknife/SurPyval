"""Whole proofs on random fits: cells and ends by themselves, and nothing above a proven fit."""
import sys,time,collections,numpy as np,warnings
sys.path.insert(0,"surpyval/tests/recurrent")  # run from the root of the repository
from test_nested_frailty_proof import fit,parts
from surpyval.recurrent import CoxLewis,CrowAMSAA
from surpyval.recurrent._nested_frailty_proof import Nested,_above_chord,_next_to_0,prove_nested
part=int(sys.argv[1]); rng=np.random.default_rng([882,part]); t0=time.time(); C=collections.Counter(); worst=collections.defaultdict(lambda:-np.inf)
while time.time()-t0<85:
    try: m=fit(rng,[CrowAMSAA,CoxLewis][part%2],int(rng.integers(2,9)),items=int(rng.integers(1,5)),covariate=bool(part//2),spread=tuple(np.exp(rng.uniform(-2.5,1,2))))
    except Exception as e: C["fit "+type(e).__name__]+=1; continue
    h,of,phi,th=parts(m); F=Nested(h,of); start=float(F.value(h.at(phi[None]),np.maximum(th,1e-6)[None])[0]) 
    def P(pairs):
        r=F.ceilings(np.tile(phi,(len(pairs),1)),np.asarray(pairs,float)); return None if r is None else (r[1],r[2])
    # cells
    for _ in range(4):
        lo=np.exp(rng.normal(-1,1.5,2)); hi=lo*np.exp(rng.exponential(1.,2)); z=rng.random(2)<.3
        ins=np.where(z,hi*rng.random(2)**3+1e-7,lo*(hi/lo)**rng.uniform(size=2))
        xs=(hi[0],) if z[0] else (lo[0],hi[0]); ys=(hi[1],) if z[1] else (lo[1],hi[1])
        r=P([(x,y) for x in xs for y in ys]+[tuple(ins)])
        if r is None: C["cell none"]+=1; continue
        n=float(h.n.sum()); more=(n*_next_to_0(hi[0]) if z[0] else F.C*_above_chord(1/hi[0],1/lo[0]))+(n*_next_to_0(hi[1]) if z[1] else h.G*_above_chord(1/hi[1],1/lo[1]))
        g=r[0][-1]-(r[0][:-1].max()+more); C["cells"]+=1; k="zero side" if z.any() else "off 0"; worst[k]=max(worst[k],g)
    e=F.largest(phi,start)
    if e is not None:
        for _ in range(3):
            q=np.exp(rng.uniform(-5,3,2)); s=int(rng.integers(2)); q[s]=e[s]*np.exp(rng.exponential(.7)); r=P([tuple(q)])
            if r: C["ends"]+=1; worst["ends"]=max(worst["ends"],r[0][0]-start)
    if np.any(th==0): C["variance 0"]+=1; continue
    t1=time.time(); v=prove_nested(h,of,phi,th); worst["sec"]=max(worst["sec"],time.time()-t1); worst["ceilings"]=max(worst["ceilings"],v[3] if v[3] else 0)
    C["proven" if v.gap is not None else "not: "+v.why]+=1
    if v.gap is not None:
        near=[tuple(th*np.exp(rng.normal(0,s,2))) for s in (.01,.1,.5,1,2,3) for _ in range(5)]
        r=P(near)
        if r: worst["above proven less gap"]=max(worst["above proven less gap"],float(r[0].max()-start-v.gap))
print("part",part,dict(C),dict(worst))
