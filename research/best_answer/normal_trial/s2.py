import sys, time, collections, random, warnings; from nb import *
warnings.simplefilter("ignore")
part,parts,N=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]); P=[1,2,3,5]
wins=[(-inf,inf),(0,inf),(2,inf),(-inf,6),(-inf,3),(0,6),(1,3),(2,5)]; types=[]
for tl,tr in wins:
    p=[x for x in P if tl<=x<=tr]
    types+=[(x,x,tl,tr) for x in p]+[(x,tr,tl,tr) for x in p if x<tr and x>tl]+[(tl,x,tl,tr) for x in p if x>tl and x<tr]+[(x,y,tl,tr) for x,y in itertools.combinations(p,2) if (x,y)!=(tl,tr)]
types=sorted(set(types))
c=3.0; la=np.linspace(np.log(1e-5),np.log(1e3),75); d=np.concatenate([-np.geomspace(1e-7,1e7,110)[::-1],[0],np.geomspace(1e-7,1e7,110)])
A,D=np.meshgrid(np.exp(la),d,indexing="ij"); S=A*A*c+D
grid={t:row(t,A,S) for t in types}
if part==0:  # my likelihood against mpmath, far out too
    import mpmath as mp; mp.mp.dps=60; rnd=random.Random(5); w=0
    def mpint(l,r,a,s):
        a,s=mp.mpf(float(a)),mp.mpf(float(s)); f=lambda x: mp.ncdf(a*x-s/a) if abs(x)<inf else mp.mpf(x>0)
        up=lambda x: mp.erfc((a*x-s/a)/mp.sqrt(2))/2 if abs(x)<inf else mp.mpf(x<0)
        return up(l)-up(r) if a*(l if l>-inf else r)-s/a>0 else f(r)-f(l)
    for _ in range(600):
        t=rnd.choice(types); i,j=rnd.randrange(75),rnd.randrange(221); g=grid[t][i,j]
        if not -300<g<300 or abs(S[i,j]/A[i,j])>1e4: continue
        num=mpint(t[0],t[1],A[i,j],S[i,j]) if t[0]<t[1] else mp.npdf(mp.mpf(float(A[i,j]))*t[0]-mp.mpf(float(S[i,j]))/mp.mpf(float(A[i,j])))*mp.mpf(float(A[i,j]))
        w=max(w,abs(float(mp.log(num/mpint(t[2],t[3],A[i,j],S[i,j])))-g))
    print("largest error of my likelihood against 60 digits:",w)
rnd=random.Random(1000+part); t0=time.time(); out=collections.Counter(); bad=[]; keep=[]
def f(z,rows): a=np.exp(z[0]); return -float(L(rows,a,a*a*c+np.sinh(z[1])))
seen=set()
while out["n"]<N and time.time()-t0<50:
    k=rnd.choice((1,2,2,3,3,4)); rows=tuple(sorted(rnd.choice(types) for _ in range(k)))
    if rows in seen: continue
    seen.add(rows); v,B,why=verdict(rows); g=sum(grid[r] for r in rows); i,j=np.unravel_index(np.argmax(g),g.shape); best=g[i,j]
    if not(best>B+1e-7) and B<inf and v!='none' or (v=='none' and B<-1e-12):   # polish from the best interior hill tops too
        top=[(i,j)]; m=g[1:-1,1:-1]; hill=(m>=g[:-2,1:-1])&(m>=g[2:,1:-1])&(m>=g[1:-1,:-2])&(m>=g[1:-1,2:]); q=np.argwhere(hill)
        top+=[(x+1,y+1) for x,y in sorted(q.tolist(),key=lambda e:-m[e[0],e[1]])[:3]]
        for x,y in top:
            if best>B+1e-7: break
            o=minimize(f,[la[x],np.arcsinh(d[y])],args=(rows,),method="Nelder-Mead",options=dict(xatol=1e-7,fatol=1e-13,maxiter=400)); best=max(best,-o.fun)
    truth="maximum" if best>B+1e-8 else "none"
    out["n"]+=1; out[(v,truth,why)]+=1
    if B<inf and best<B-1e-2: out["B not approached"]+=1; bad.append(("B too high?",rows,B,best,why))
    if (v=="maximum" and truth=="none") or (v=="none" and truth=="maximum"): bad.append((rows,v,B,best,why))
    if v=="compare": keep.append((rows,B,best,truth,why))
print(part,"%.0fs"%(time.time()-t0)); [print("  ",k,n) for k,n in sorted(out.items(),key=str)]; print("  bad",len(bad),bad[:5]); print("  cmp",[k for k in keep if k[3]=="none"][:4])
import pickle; pickle.dump(keep,open(f"cmp{part}.pkl","wb"))
