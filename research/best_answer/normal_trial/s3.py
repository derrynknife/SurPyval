import sys, time, collections; from tri import *; import random
part=int(sys.argv[1]); rng=np.random.default_rng(900+part); t0=time.time(); c=collections.Counter(); bad=[]; cost=[]; first=collections.Counter(); left=[]
def search(rows):   # my own search, from many starts, on the likelihood of step 2
    best=-inf; cc=np.mean([r[2] for r in rows]+[r[3] for r in rows]); f=lambda z:-float(L(rows,np.exp(z[0]),np.exp(2*z[0])*cc+np.sinh(z[1])))
    for a in (-6,-3,-1.5,-.5,.5):
        for s in (-1.5,0,1.5):
            o=minimize(f,[a,s],method="Nelder-Mead",options=dict(xatol=1e-7,fatol=1e-12,maxiter=500)); best=max(best,-o.fun)
    return best
while time.time()-t0<55:
    n=int(rng.choice((4,6,10,20,40))); late=rng.random()<.5; tr0=float(rng.choice((11.,13.))); mean=float(rng.choice((9.,12.,15.))); rows=[]
    while len(rows)<n:
        x=rng.normal(mean,3); l=float(rng.uniform(2,8)) if late else 4.
        if not l<x<tr0: continue
        u=rng.random(); q=float(rng.uniform(l,tr0))
        rows.append((x,x,l,tr0) if u<.5 else ((q,tr0,l,tr0) if x>q else (l,q,l,tr0)) if u<.8 else (max(l,np.floor(x)),min(tr0,np.floor(x)+1),l,tr0))
    v,B,why=verdict(rows); first[v]+=1
    if v=="none" and B==inf: continue
    t1=time.time(); s,k=settle(rows,B); dt=time.time()-t1; best=search(rows) if v=="compare" or rng.random()<.3 else None
    if best is not None: truth="maximum" if best>B+1e-6 else "not above B"; c[(v,s,truth)]+=1; bad+= [(rows,v,s,truth,best-B)] if s in("not above B","maximum") and s!=truth else []
    elif s=="maximum" and v=="none": bad.append((rows,v,s,"-",None))
    if v=="compare": cost.append((dt,k)); left+= [rows] if s not in("not above B","maximum") else []
print(part,"before the fit",dict(first)); [print("   ",k,n) for k,n in sorted(c.items(),key=str)]
print("  bad",len(bad),[ (len(b[0]),)+b[1:] for b in bad[:4]]); cost=np.array(cost); print("  seconds, triangles: median",np.median(cost,0),"max",cost.max(0))
