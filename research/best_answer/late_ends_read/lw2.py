import pickle,glob,sys,collections,math
def L(d):
    o={}
    for f in glob.glob(f"../lw_{d}[0-9].pkl"): o.update(pickle.load(open(f,"rb")))
    return o
def lab(v): return v[0]
A=L(sys.argv[1]); C=collections.Counter(); ex={}
for (s,nm,E) in A:
    if E in(math.inf,1e3): continue
    a,b=A[s,nm,E],A.get((s,nm,math.inf))
    if b and lab(a)!=lab(b): C["%g"%E,a[5],lab(a),"never:",lab(b)]+=1; ex.setdefault((a[5],lab(a),lab(b)),(s,nm,E,a[6]))
print(sys.argv[1],len(A),"fits; differ from a window that never ends:",sum(C.values())); [print(v,k) for k,v in C.most_common(25)]; [print(k,v) for k,v in list(ex.items())[:12]]
if len(sys.argv)>2:
    B=L(sys.argv[2]); D=collections.Counter(); e2={}
    for k in A:
        if k in B and lab(A[k])!=lab(B[k]): D["%g"%k[2],A[k][5],lab(B[k]),"->",lab(A[k])]+=1; e2.setdefault((A[k][5],lab(B[k]),lab(A[k])),(k,A[k][6]))
    print("moved",sum(D.values())); [print(v,k) for k,v in D.most_common(40)]; [print(k,v) for k,v in list(e2.items())[:15]]
