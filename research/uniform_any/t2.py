import numpy as np,sys,time
from ref import *; import bb
r=np.random.default_rng(int(sys.argv[1])); worst=0; tot=0; bad=0; cs=[]
for i in range(int(sys.argv[2])):
    kind=int(r.integers(1,64)); 
    if not kind&15: continue
    R=rows(r,kind,int(r.integers(2,9))); Q=bb.Rows(R)
    if Q.al>Q.be: continue
    if Q.al==Q.be and R[5].any(): continue
    t=time.time(); out=bb.solve(Q,1e-6,60000); t=time.time()-t
    best,at,seen,left,cap=out; a=-at[1]/at[0]; b=a+1/at[0]
    # brute force
    gA=np.unique(np.r_[Q.f,Q.f-1e-7,Q.al-np.geomspace(1e-6,1e6,60)]); gB=np.unique(np.r_[Q.f,Q.f+1e-7,Q.be+np.geomspace(1e-6,1e6,60)])
    gA=gA[gA<=Q.al]; gB=gB[gB>=Q.be]; bf=-np.inf
    for x in gA:
        for y in gB:
            v=L(R,x,y)
            if v>bf: bf,ar=v,(x,y)
    tot+=1; cs.append(seen)
    if bf>best+2e-6 or left is not None:
        bad+=1; print("kind",kind,"best",best,(a,b),"brute",bf,ar,"seen",seen,"left",None if left is None else (len(left[0]),set(left[1].tolist()),left[2].max()),"cap",cap)
        if bf>best+2e-6: print([z.tolist() for z in R])
print(tot,"bad",bad,"boxes",np.percentile(cs,[50,90,100]))
