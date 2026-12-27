"""Merges of a branch: whether the list of read theorems and the rows of the record are the union of what the two parents changed."""
import subprocess,re,sys,tomllib,ast,json
def show(r,p):
    q=subprocess.run(["git","show",f"{r}:{p}"],capture_output=True,text=True); return q.stdout if q.returncode==0 else None
def read(r):
    t=show(r,"surpyval/utils/theorems.py"); 
    if not t: return {}
    for n in ast.parse(t).body:
        tg=getattr(n,"target",None) or (n.targets[0] if isinstance(n,ast.Assign) else None)
        if getattr(tg,"id","")=="_READ": return ast.literal_eval(n.value)
def exp(s):
    out=set()
    for part in s.split(";"):
        part=part.strip(); m=re.match(r"(Lemma|Corollary|Proposition|Theorem)?\s*(.*)",part); k=m[1] or "T"
        for q in m[2].split(","):
            q=q.strip()
            if re.fullmatch(r"\d+-\d+",q): a,b=map(int,q.split("-")); out|={(k,str(i)) for i in range(a,b+1)}
            elif q: out.add((k,q))
    return out
P="surpyval/tests/conformance/proof_record.toml"
def rows(r):
    t=tomllib.loads(show(r,P) or ''); return t
for m in subprocess.run("git rev-list --merges --first-parent --reverse 16af92afb..HEAD",shell=True,capture_output=True,text=True).stdout.split():
    a,b=subprocess.run(["git","log","-1","--format=%P",m],capture_output=True,text=True).stdout.split(); base=subprocess.run(["git","merge-base",a,b],capture_output=True,text=True).stdout.strip()
    R={k:read(v) for k,v in dict(m=m,a=a,b=b,o=base).items()}
    print("==",m[:9]); 
    for pg in sorted(set().union(*R.values())):
        e={k:exp(R[k].get(pg,"")) for k in R}; want=(e["a"]|e["b"])-(e["o"]-e["a"])-(e["o"]-e["b"])
        if e["m"]!=want: print("  READ",pg,"extra",e["m"]-want,"missing",want-e["m"])
    T={k:rows(v) for k,v in dict(m=m,a=a,b=b,o=base).items()}
    def flat(t):
        out={}
        for k,v in t.items():
            if isinstance(v,dict):
                for q,w in v.items(): out[(k,q)]=json.dumps(w,sort_keys=True,default=str)
            elif isinstance(v,list):
                for i,w in enumerate(v): out[(k,(w.get("models",""),w.get("data",""),w.get("on",""),w.get("section","")) if isinstance(w,dict) else i)]=json.dumps(w,sort_keys=True,default=str)
            else: out[(k,)]=json.dumps(v)
        return out
    F={k:flat(v) for k,v in T.items()}; n=0
    for k in sorted(set().union(*F.values()),key=str):
        v={q:F[q].get(k) for q in F}
        exp3=v["a"] if v["b"]==v["o"] else v["b"] if v["a"]==v["o"] else v["a"] if v["a"]==v["b"] else "BOTH"
        if v["m"]!=exp3: n+=1; print("  ROW",k,"both changed" if exp3=="BOTH" else "HAND"); [print("     ",q,(v[q] or "-")[:900]) for q in "oabm"] if n<=14 else None
    print("  rows",len(F["m"]),"odd",n)
