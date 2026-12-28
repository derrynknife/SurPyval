import pickle,glob,collections,math
def L(d):
    o={}
    for f in glob.glob(f"../lw_{d}[0-9].pkl"): o.update(pickle.load(open(f,"rb")))
    return o
A,B=L("n"),L("b"); C=collections.Counter(); D=collections.Counter(); ex={}
for k,a in A.items():
    s,nm,E=k; w=A.get((s,nm,math.inf))
    if E in(math.inf,1e3) or not w or w[0] not in("verified","not proven"): continue
    if a[0] in("no finite maximum","unverified") or a[2] is None:
        near=a[2] is not None and max(abs(p-q)/(abs(q)+1e-300) for p,q in zip(a[2],w[2]))<1e-3
        C[nm,"%g"%E,a[0],"params right" if near else "params WRONG", "dev:"+(B[k][0] if k in B else "?")]+=1; ex.setdefault((nm,a[0],near),(k,a[6],a[5],a[2],w[2],a[3],w[3],a[1]))
for x in sorted(C.items(),key=lambda t:-t[1])[:30]: print(x[1],x[0])
for k,v in list(ex.items())[:14]: print(k,v)
print("raised where never-ending does not:",sum(a[2] is None and A[k[0],k[1],math.inf][2] is not None for k,a in A.items() if k[2]!=1e3 and (k[0],k[1],math.inf) in A), "reverse",sum(a[2] is not None and A[k[0],k[1],math.inf][2] is None for k,a in A.items() if k[2]!=1e3 and (k[0],k[1],math.inf) in A))
# lost against dev: estimates or labels worse
W=[(k,B[k][0],a[0],B[k][3],a[3]) for k,a in A.items() if k in B and B[k][3] is not None and a[3] is not None and a[3]>B[k][3]+1e-5]; print("ends lower than dev:",len(W),W[:8])
print("---- raised only with an end"); [print(k,a[1][:120],"| never:",A[k[0],k[1],math.inf][0],"| dev",B[k][0] if k in B else "?") for k,a in A.items() if k[2]!=1e3 and a[2] is None and (k[0],k[1],math.inf) in A and A[k[0],k[1],math.inf][2] is not None]
print("---- lower by family",collections.Counter((k[1],b,a) for k,b,a,p,q in W)); print(sorted([(round(q-p,6),k,b,a) for k,b,a,p,q in W],reverse=True)[:10])
