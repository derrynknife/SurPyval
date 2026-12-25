import sys, time, collections; from tri import *; import random
part=int(sys.argv[1]); rng=np.random.default_rng(4000+part); t0=time.time(); c=collections.Counter(); bad=[]; cost=[]; first=collections.Counter()
la=np.linspace(np.log(1e-4),np.log(30),50); dd=np.concatenate([-np.geomspace(1e-5,1e4,45)[::-1],[0],np.geomspace(1e-5,1e4,45)])
def search(rows):   # independent: the likelihood of step 2 on a grid, then climbed from its hill tops
    cc=np.mean([q for r in rows for q in r if abs(q)<inf]); A,D=np.meshgrid(np.exp(la),dd,indexing="ij"); g=L(rows,A,A*A*cc+D); g=np.where(np.isfinite(g),g,-1e9)
    m=g[1:-1,1:-1]; hill=np.argwhere((m>=g[:-2,1:-1])&(m>=g[2:,1:-1])&(m>=g[1:-1,:-2])&(m>=g[1:-1,2:]))+1; best=g.max()
    f=lambda z:-float(L(rows,np.exp(z[0]),np.exp(2*z[0])*cc+np.sinh(z[1])))
    for i,j in [np.unravel_index(g.argmax(),g.shape)]+sorted(hill.tolist(),key=lambda e:-g[e[0],e[1]])[:2]:
        o=minimize(f,[la[i],np.arcsinh(dd[j])],method="Nelder-Mead",options=dict(xatol=1e-8,fatol=1e-13,maxiter=400)); best=max(best,-o.fun)
    return best
while time.time()-t0<52:
    n=int(rng.choice((4,6,10,20,40))); wt=rng.integers(3); mean=float(rng.choice((9.,12.,15.))); tr0=[11.,13.,inf][wt]; rows=[]
    while len(rows)<n:
        x=rng.normal(mean,4); l=float(rng.uniform(4,10))
        if not l<x<tr0: continue
        u=rng.random(); q=float(rng.uniform(l,min(tr0,l+8)))
        rows.append((x,x,l,tr0) if u<.5 else ((q,tr0,l,tr0) if x>q else (l,q,l,tr0)) if u<.8 else (max(l,np.floor(x)),min(tr0,np.floor(x)+1),l,tr0))
    v,B,why=verdict(rows); first[("open" if wt==2 else "closed",v)]+=1
    if B==inf or (v=="maximum" and rng.random()>.15): continue
    t1=time.time(); s,k=settle(rows,B); dt=time.time()-t1; best=search(rows); truth="maximum" if best>B+1e-6 else "not above B"; c[(v,s,truth)]+=1
    if s in("not above B","maximum") and (s!=truth or (s,v)==("maximum","none")): bad.append((n,v,s,truth,float(best-B),rows if n<7 else ""))
    if v=="compare": cost.append((dt,k))
print(part,"before the fit",dict(first)); [print("   ",k,n) for k,n in sorted(c.items(),key=str)]
print("  bad",len(bad),bad[:5]); cost=np.array(cost); print("  seconds, triangles: median",np.median(cost,0),"max",cost.max(0))
