"""python compare.py DIR: the branch (fo) beside dev (dn) and 0.36 (wf0)."""
import glob,json,sys,collections as C
L=lambda t:{r[0]:r for f in glob.glob(f"{sys.argv[1]}/{t}.[0-7]") for l in open(f) if l.endswith("]\n") for r in [json.loads(l)]}
A,B,O=L("fo"),L("dn"),L("wf0"); K=[k for k in A if k in B]; n=C.Counter()
print("fits",len(K),"seconds fo/dn",round(sum(A[k][5] for k in K)),round(sum(B[k][5] for k in K)))
strip=lambda w:[" ".join(c for c in s.split() if not any(d.isdigit() for d in c)) for s in w]
for k in K:
    a,b,o=A[k],B[k],O.get(k)
    if "LATE" in (a[1],b[1]): n["late"]+=1; print("LATE",k,a[1],b[1],a[5],b[5]); continue
    if a[1]!=b[1]: n["label"]+=1; print("LABEL",k,a[1:3],b[1:3],o and o[1:3],a[5],b[5])
    elif strip(a[4])!=strip(b[4]): n["words"]+=1; print("WORDS",k,a[1],[x[:160] for x in a[4]],[x[:160] for x in b[4]])
    if a[2] is not None and b[2] is not None and abs(a[2]-b[2])>1e-6*(1+abs(b[2])): n["likelihood"]+=1; print("LL",k,a[1],a[2],b[1],b[2],"0.36",o and o[1:3])
    elif a[2]!=b[2]: n["last digits"]+=1
    if a[2] is not None and o and o[2] is not None and a[2]>o[2]+1e-4*(1+abs(o[2])) and a[1] not in("unverified","no finite maximum","local maximum"): n["lower than 0.36, untold"]+=1; print("BELOW 0.36",k,a[1:3],b[1:3],o[1:3])
    if a[5]>2*b[5]+2 or b[5]>2*a[5]+2: n["time"]+=1; print("TIME",k,a[1],a[5],b[5])
print(dict(n))
