# the same with heavy ties, and one age moved until the slope at the limit law is just above 0
import sys,time,numpy as np, surpyval as sp
from surpyval.univariate.parametric.fitters import offset_spacings as o, spacings_proof as spp
np.seterr(all="ignore")
seed=int(sys.argv[1]); rng=np.random.default_rng(seed); t0=time.time()
def rows(x,n): return spp.spacings_of(x,np.zeros(len(x)),n)
tot=near=flag=wrong=verd=0; ex=[]
while time.time()-t0<50:
    tot+=1; d=(sp.Weibull,sp.LogNormal,sp.LogLogistic)[tot%3]
    k=int(rng.integers(4,8)); x=np.sort(np.round(rng.normal(20,4,k),2))
    if len(set(x))<k: continue
    n=np.where(rng.random(k)<.5,rng.integers(1,60,k),1).astype(float); n[0]=1
    def at(g,e=None):
        xx=np.r_[x[:-1],x[-2]+g]; ov=o._Offsets(d,rows(xx,n)); L=ov.best_at(1.,ov.start(1.))
        if L is None: return None
        q=ov.best_at(.9999,L[2]); return None if q is None else (q[0]-L[0],ov,L,xx)
    lo,hi=.01,80.; a,b=at(lo),at(hi)
    if not a or not b or a[0]*b[0]>=0: continue
    up=b[0]>0
    for _ in range(11):
        m=np.sqrt(lo*hi); q=at(m)
        if not q: break
        if (q[0]>0)==up: hi=m
        else: lo=m
    for kk in (1.002,1.01,1.03,1.08):
        q=at(hi*kk if up else lo/kk)
        if not q or q[0]<=0: continue
        _,ov,L,xx=q; near+=1
        for f in (.8,.9,.95):
            c=ov.ceiling(1.,f,L,ov.best_at(f,L[2]))
            if c and c[1]:
                flag+=1
                inn=max(((ov.best_at(e,L[2]) or (-np.inf,))[0],e) for e in 1-(1-f)*np.array([.01,.03,.1,.3,.6]))
                if inn[0]>L[1]+1e-9:
                    wrong+=1; v=o.best_offset(d,rows(xx,n)); verd+=v.exists is False
                    ex.append((v.exists,d.name,xx.tolist(),n.tolist(),f,inn[0]-L[1],inn[1],c[0]-L[0]))
print(seed,"n",tot,"near",near,"flag",flag,"wrong",wrong,"false none",verd)
ex.sort(key=lambda t:(t[0] is not False,-t[5])); [print(q) for q in ex[:3]]
