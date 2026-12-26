"""Theorem 5's condition 1 against npmle_existence, on every late-entry sample of up to three units with ages up to 4 (one cause).
missing: some failure may lie in a step that no unit ran through and that is followed by an entry, and in no step that no unit ran through and none entered after: its chance rises for ever at no cost."""
import itertools,time,numpy as np
from collections import Counter
from surpyval.univariate.regression.proportional_hazards._interval_npmle import find_atoms
T=4; kinds=[]
for tl in range(0,T):
    for l in range(tl,T):
        kinds.append((l,l,1,tl)) if l>tl or tl==0 and l>0 else None
        for r in range(l+1,T+1): kinds.append((l,r,2,tl))
        if l+1<=T: kinds.append((l+1,l+1,0,tl))
C=Counter(); ex={}; t0=time.time(); tot=0
for N in (1,2,3):
    for rows in itertools.combinations_with_replacement(kinds,N):
        if all(k[3]==0 for k in rows) or all(k[2]==1 for k in rows): continue
        xl,xr,c,tl=(np.array(v,float) for v in zip(*rows)); tl=np.where(tl==0,-np.inf,tl)
        try: at=find_atoms(xl,np.where(c==1,np.inf,xr),c.astype(int),tl,np.ones(N))
        except Exception as e: C["raised "+type(e).__name__]+=1; ex.setdefault("raised",repr(e)); continue
        m=at.left.size; j=np.arange(m); w,a,b,f=at.w,at.a,at.b,at.finite
        ran=((w[:,None]<=j)&(j<a[:,None])).any(0); entry=np.array([(w>i).any() for i in j]); within=(a[:,None]<=j)&(j<=b[:,None])&f[:,None]
        # a failure whose support reaches the last step is written as finite=False
        fail=within if True else None; sup=(a[:,None]<=j)&(j<=b[:,None]); died=(c!=1)
        lies=sup&died[:,None]; viol=lies.any(0)&~ran&entry; free=~ran&~entry
        missing=any((lies[i]&viol).any() and not (lies[i]&free).any() for i in range(N)); tot+=1
        k=(at.verdict,"condition 1 "+("fails" if viol.any() else "holds"),"missing" if missing else "there"); C[k]+=1; ex.setdefault(k,rows)
        if time.time()-t0>70: break
print(tot,round(time.time()-t0)); [print(k,v,ex.get(k)) for k,v in C.items()]
