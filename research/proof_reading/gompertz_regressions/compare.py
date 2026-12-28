"""python compare.py DIR: the branch (gg) beside dev (gd) and 0.36 (wf0)."""
import glob,json,sys,collections as C
L=lambda t:{r[0]:r for f in glob.glob(f"{sys.argv[1]}/{t}.[0-7]") for l in open(f) if l.endswith("]\n") for r in [json.loads(l)]}
A,B,O=L("gg"),L("gd"),L("wf0"); K=[k for k in A if k in B]; n=C.Counter(); err=lambda r:r[1][0]=="!"
strip=lambda w:sorted(" ".join(c for c in s.split() if not any(d.isdigit() for d in c)) for s in w or [])
f=lambda r:r and [r[1],r[2] if r[2] is None else round(r[2],6)]
print("fits",len(K),"seconds",round(sum(A[k][6] for k in K)),round(sum(B[k][6] for k in K)))
for k in K:
    a,b,o=A[k],B[k],O.get(k)
    if "LATE" in(a[1],b[1]): n["late"]+=1; print("LATE",k,f(a),f(b),a[6],b[6]); continue
    if err(a)!=err(b): n["raises" if err(a) else "no longer raises"]+=1; print("RAISES",k,f(a),(a[3] or "")[:150] if err(a) else "",f(b),f(o)); continue
    if err(a): n["both raise"]+=1; continue
    d=a[2]-b[2]; t=1e-6*(1+abs(b[2]))
    if abs(d)>t: n["lower" if d>0 else "higher"]+=1; print("LOWER" if d>0 else "higher",k,f(a),f(b),"0.36",f(o),a[3],"was",b[3])
    elif a[1]!=b[1]: n["label"]+=1; print("LABEL",k,f(a),f(b),f(o))
    if len(set(a[5]))!=len(a[5]) and len(set(b[5]))==len(b[5]): n["said twice"]+=1; print("TWICE",k,a[5])
    if abs(d)<=t and strip(a[5])!=strip(b[5]): n["words"]+=1; print("WORDS",k,[x[:200] for x in a[5]],"|",[x[:200] for x in b[5]])
    if o and not err(o) and o[1]!="LATE" and a[2]>o[2]+1e-4*(1+abs(o[2])) and a[1] in("verified","not proven"): n["below 0.36, untold"]+=1; print("BELOW 0.36",k,f(a),f(b),f(o))
    if a[6]>2*b[6]+3: n["slow"]+=1; print("SLOW",k,a[1],a[6],b[6])
print(dict(n))
