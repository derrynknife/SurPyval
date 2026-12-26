"""no_best_curve directly near ties: must be False if any curve beats the limit; also cover's tie with verified"""
import sys
from trial import *; from surpyval.recurrent.parametric._growth_proof import no_best_curve,power_law_falls_to_0
from collections import Counter
r=np.random.default_rng(int(sys.argv[1]));C=Counter()
for k in range(int(sys.argv[2])):
    off=0. if r.random()<.3 else 10.0**r.uniform(-1,11); nm=["GO","YA","RA","MO","PL"][k%5]
    J=int(r.integers(1,4));m=int(r.integers(1,5)); eps=10.0**-r.uniform(1,9)*r.choice([-1,1])
    ln=[10.0]*J if r.random()<.5 else list(r.uniform(2,10,J))
    ev=[]
    for i in range(J):
        ev.append(np.sort(r.random(m))*ln[i])
    # shift all times to put the mean at the limit's, plus eps
    allw=sum(l*l/2 for l in ln)/sum(ln); cur=np.mean(np.concatenate(ev)); 
    sh=allw-cur+eps
    rows=[];bad=False
    for i in range(J):
        a=off
        for v in ev[i]+sh:
            if not 0<v<ln[i] : bad=True
            rows.append((i,a,float(off+v),None));a=float(off+v)
        rows.append((i,a,off+ln[i],0))
    if bad or any(b<=a for _,a,b,_ in rows): continue
    if r.random()<.5: # counts
        rows=[(i,a,b,None if n is None and r.random()<.3 else (1 if n is None else 0)) for i,a,b,n in rows]
    try:d=data(rows)
    except Exception: continue
    ans=no_best_curve(F[nm],d) or (nm=="PL" and power_law_falls_to_0(d.split_for_nhpp_likelihood()))
    b=search(nm,rows,-12,4,65); l=limit0(nm,rows).values()
    if not l: continue
    g=float(b[0]-max(l)); C[nm,ans,"above" if g>1e-13 else "tie" if g>-1e-13 else "below"]+=1
    if ans and g>0: print("FALSE REFUSAL",nm,k,off,g,mp.nstr(b[1],5),len(rows))
for x in sorted(C.items(),key=str):print(x)
