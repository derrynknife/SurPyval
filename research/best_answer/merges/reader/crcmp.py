import json; from collections import Counter
L=lambda w:{(x[0],x[1]):x for x in map(json.loads,open("../wt/cr_"+w))}
m,b,d=L("sw"),L("sw2"),L("rec"); K=[k for k in m if k in b and k in d]; C=Counter(); n=0
for k in K:
    M,B,D=m[k][2:],b[k][2:],d[k][2:]; same=(M==B,M==D); C[k[1],"as branch" if same[0] else "","as dev" if same[1] else "","" if any(same) else "OWN"]+=1
    if not any(same) and n<14: n+=1; print(k,"\n  BR",B,"\n  DEV",D,"\n  MG",M)
print(len(K)); print(*sorted(map(str,C.items())),sep="\n"); print("example",[ (k,m[k][2:]) for k in K if m[k][1]=="panel"][:2]); print(Counter((k[1],m[k][2][0]) for k in K))
