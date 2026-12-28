import pickle,glob,collections,math
def L(d):
    o={}
    for f in glob.glob(f"../lw_{d}[0-9].pkl"): o.update(pickle.load(open(f,"rb")))
    return o
A,B=L("n"),L("b"); R={"verified":4,"not proven":3,"local maximum":3,"unverified":2,"no finite maximum":1}; C=collections.Counter(); K=[k for k in A if k in B]
for k in K:
    a,b=A[k][0],B[k][0]
    if a!=b and a in R and b in R: C["weaker" if R[a]<R[b] else "stronger" if R[a]>R[b] else "level",b,a,k[1] if R[a]<R[b] else "", "never: "+A[k[0],k[1],math.inf][0] if R[a]<R[b] and (k[0],k[1],math.inf) in A else ""]+=1
print(len(K),"in both; moved",sum(A[k][0]!=B[k][0] for k in K)); [print(v,k) for k,v in sorted(C.items(),key=lambda t:-t[1])]
