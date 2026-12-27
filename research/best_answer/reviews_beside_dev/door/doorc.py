import json,glob,sys,collections as co,numpy as np
def L(t):
    d={}; e=0
    for f in glob.glob(f"{t}_*.jsonl"):
        for l in open(f):
            r=json.loads(l)
            if r=="done": e+=1
            else: d[tuple(r[0])]=r[1:]
    return d,e
(A,a),(B,b)=L(sys.argv[1]),L(sys.argv[2]); print("lines",len(A),len(B),"done",a,b); S=co.defaultdict(list); dirs=co.Counter()
def far(p,q,t):
    if isinstance(p,str) or isinstance(q,str): return p!=q
    p,q=np.array(p,float),np.array(q,float)
    if p.shape!=q.shape: return True
    with np.errstate(all="ignore"): return not np.all((p==q)|(np.isnan(p)&np.isnan(q))|(np.abs(p-q)<=t*np.maximum(np.abs(p),np.abs(q))))
for k in A.keys()&B.keys():
    (p,wp),(q,wq)=A[k],B[k]
    if isinstance(p,str) or isinstance(q,str):
        if p==q: S["same refusal"].append((k,p[:90]))
        elif isinstance(q,str) and not isinstance(p,str): S["NOW REFUSED"].append((k,p["maximum"],p["neg_ll"],q[:160]))
        elif isinstance(p,str) and not isinstance(q,str): S["now fitted"].append((k,p[:160],q["maximum"],q["params"]))
        else: S["other refusal"].append((k,p[:140],q[:140]))
        continue
    dirs[(k[0],q["opt"]=="direct")]+=1; d=q["neg_ll"]-p["neg_ll"]; t=1e-6*max(1,abs(p["neg_ll"])*1e-3)
    bits="untouched" if p==q and wp==wq else None
    if bits: S["the same to the bit"].append((k,)); continue
    if not np.isfinite(q["neg_ll"]) or d>t: S["LOWER"].append((k,d,p["maximum"],q["maximum"],p["params"],q["params"],q["opt"]))
    elif d<-t: S["higher"].append((k,-d,p["maximum"],q["maximum"]))
    if p["maximum"]!=q["maximum"] and not (len(sys.argv)>4 and p["maximum"]=="not applicable" and q["maximum"]=="verified") or p["exists"]!=q["exists"]: S[f"label {p['maximum']}/{p['exists']} -> {q['maximum']}/{q['exists']}"].append((k,))
    if set(wp)-set(wq): S["WARNING LOST"].append((k,sorted(set(wp)-set(wq))[0][:200],q["maximum"]))
    if set(wq)-set(wp): S["warning new"].append((k,sorted(set(wq)-set(wp))[0][:200]))
    for f in ("attr","res"):
        g=set(p[f] or [])-set(q[f] or []); 
        if g: S[f"{f} GONE: "+",".join(sorted(g))].append((k,))
    if far(p["params"],q["params"],1e-4) and abs(d)<=t: S["params off by over 1e-4"].append((k,p["params"],q["params"]))
    for f in p:
        if f in("params","neg_ll","maximum","exists","opt","res","attr","gamma","p","f0","gap","nll"): continue
        pe,qe=isinstance(p[f],str) and p[f][:3]=="ERR",isinstance(q.get(f),str) and q[f][:3]=="ERR"
        if qe and not pe: S[f"{f}: NOW AN ERROR"].append((k,q[f]))
        elif pe and not qe: S[f"{f}: error gone"].append((k,p[f]))
        elif far(p[f],q.get(f),1e-3) and not far(p["params"],q["params"],1e-4): S[f"{f} off by over 0.1%"].append((k,p[f][:4],q[f][:4]))
m=int(sys.argv[3]) if len(sys.argv)>3 else 5; print("direct?",dict(dirs))
for w in sorted(S,key=lambda w:(w in("same refusal","the same to the bit","higher"),w)):
    print("--",w,len(S[w]),dict(co.Counter((k[0][0],k[0][2]) for k in S[w]).most_common(6)))
    if w not in("same refusal","the same to the bit"): [print("     ",*[str(v)[:230] for v in t]) for t in sorted(S[w],key=str)[:m]]
