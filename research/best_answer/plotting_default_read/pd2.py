import pickle,collections,numpy as np
A=pickle.load(open("../pd_n.pkl","rb")); B=pickle.load(open("../pd_b.pkl","rb")); C=collections.Counter(); M=[]
assert A.keys()==B.keys()
for k in A:
    same=str(A[k])==str(B[k]); g=("MPP default" if len(k)==4 and k[2]=="MPP" and k[3] is None else k[2] if len(k)==4 else k[0]); C[g,"same" if same else "MOVED","error" if isinstance(A[k],str) else ""]+=1
    if not same and g!="MPP default": M.append((k,str(B[k])[:90],str(A[k])[:90]))
    if g=="MPP default":
        f=B[k[:3]+("Fleming-Harrington",)]; C["default = named FH of the base",str(A[k])==str(f)]+=1
        if isinstance(A[k],str)!=isinstance(B[k],str): M.append((k,B[k],A[k]))
        if k[0] in(2,3) and not same: M.append(("no ties yet moved",k,B[k],A[k]))
for k,v in sorted(C.items(),key=str): print(v,k)
print(len(M)); [print(m) for m in M[:20]]
