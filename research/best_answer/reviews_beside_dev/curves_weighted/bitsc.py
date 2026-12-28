import pickle,numpy as np
A,B=[pickle.load(open(f"cw/{t}.pkl","rb")) for t in("cb","cw")]; dR=0;mx=0;n=0;ex=[]
for k in A:
    a,b=A[k],B[k]; n+=1; f=np.isfinite(a[1])&(np.abs(a[1])>1e-12)&(b[1]!=0)
    if not np.array_equal(a[1][f],b[1][f]): dR+=1; mx=max(mx,np.max(abs(a[1][f]-b[1][f])))
    va,vb=np.atleast_2d(a[2]),np.atleast_2d(b[2]); ok=np.isfinite(va)&np.isfinite(vb); 
    if np.any((vb<va*(1-1e-9)-1e-12)&ok): ex.append(k)
print("curves",n,"estimates that differ where not 0 or nan",dR,mx,"| variance below the old one somewhere",len(ex))
for k in ex[:4]: print(k,"\n old",A[k][2],"\n new",B[k][2])
