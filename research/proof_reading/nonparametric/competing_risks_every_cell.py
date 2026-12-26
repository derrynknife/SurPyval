import numpy as np,time,warnings,surpyval as sp; warnings.simplefilter("ignore")
from surpyval import CompetingRisks
rng=np.random.default_rng(20261233); t0=time.time(); k=bad=0; w=0; st={}
while time.time()-t0<30:
    n=int(rng.integers(2,12)); xl=rng.integers(0,6,n)*1.; xr=xl+rng.integers(0,4,n); inf=rng.random(n)<.25; xr[inf]=np.inf; xl[xr==0]=1.; xr[xr==0]=1.
    e=np.array([["a","b"][v] for v in rng.integers(0,2,n)],object); e[inf]=None
    mask=(~inf)&(rng.random(n)<.2); e[mask]=None
    z0=mask&(xl==xr); xr[z0]=np.inf; inf=inf|z0
    if inf.all() or not (e!=None).any(): continue
    try: m=CompetingRisks.fit(xl=xl,xr=xr,e=e,masked="include")
    except Exception as ex: st[str(ex)[:70]]=st.get(str(ex)[:70],0)+1; continue
    if m.maximum!="verified" or not hasattr(m,"atom_mass"): st[m.maximum]=st.get(m.maximum,0)+1; continue
    lab={v:q for q,v in m.event_idx_map.items()}
    a,b,M,cz=map(np.asarray,(m.atom_lower,m.atom_upper,m.atom_mass,m.atom_cause))
    v=np.unique(np.r_[0,xl,xr[~inf]]); pts=np.sort(np.r_[v,v+.5]); pr=np.zeros(n); cells=np.zeros((n,len(pts)*2+1))
    for i in range(n):
        ok=np.array([e[i] is None or lab[c]==e[i] for c in cz],bool)
        ins=(a==b)&(a==xl[i]) if xl[i]==xr[i] else np.where(a==b,(a>xl[i])&(a<=xr[i]),(a>=xl[i])&(b<=xr[i]))
        pr[i]=M[ok&ins].sum()+(m.beyond if inf[i] else 0)
        p=(pts==xl[i]) if xl[i]==xr[i] else (pts>xl[i])&(pts<=xr[i])
        for j,q in enumerate("ab"): cells[i,j*len(pts):(j+1)*len(pts)]=p&(e[i] is None or e[i]==q)
        cells[i,-1]=inf[i]
    g=(cells/pr[:,None]).sum(0).max()-n; k+=1; w=max(w,g); bad+=not g<1e-6
print("competing risks, windows and masked causes",k,"worst",w,"false",bad,st)
