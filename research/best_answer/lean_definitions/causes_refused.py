"""Where _alone.refusal says none (or many), do the hypotheses of a Lean theorem hold? And the other way round."""
import numpy as np, surpyval as sp, warnings, itertools, collections
from surpyval.univariate.competing_risks import _alone
warnings.filterwarnings("ignore")
rng=np.random.default_rng(29122033); inf=np.inf
LOG=["Weibull","LogNormal","LogLogistic"]; AGE=["Normal","Logistic","Gumbel"]; RATE=["Exponential","Rayleigh"]
OTHER=["Gamma","BirnbaumSaunders","ExpoWeibull"]          # factor, gather
start=lambda d:-inf if d in AGE else 0.
scale=lambda d:"log" if d in LOG else "age" if d in AGE else None
gathers=lambda d:d in LOG+AGE+OTHER
# a row: (entry, kind, l, r, k, n)   kind: at (l), run (l), win, unk
def allows(k,t,row):
    e,kd,l,r,j,n=row
    if e>t: return False
    if kd=="at": return (j==k and l==t) or (j!=k and l<=t)
    if kd=="run": return l<=t
    if kd=="win": return l<r and ((j==k and l<=t<=r) or (j!=k and l<t))
    return l<r and l<=t<=r
def p1(rows,d,k):
    ex=[r for r in rows if r[1]=="at" and r[4]==k]
    if not ex or not gathers(d[k]): return False
    t=ex[0][2]; return all(start(x)<t for x in d) and all(allows(k,t,r) for r in rows)
def after(k,t0,t,row):
    e,kd,l,r,j,n=row
    if kd=="at": return j!=k and e<=l<=t0
    if kd=="run": return e<=l<=t0
    if kd=="win": return l<r and e<=l and ((j==k and l==t0 and t<=r) or (j!=k and r<=t0))
    return l<r and e<=l and l<=t0 and t<=r
def p2(rows,d,k):
    own=[r for r in rows if r[1]=="win" and r[4]==k]
    if not own or not gathers(d[k]): return False
    t0=own[0][2]; ends=[r[3] for r in rows if r[1]=="unk" or (r[1]=="win" and r[4]==k)]
    t=min(ends); return t>t0 and start(d[k])<=t0 and all(after(k,t0,t,r) for r in rows)
def p3(rows,d,k):
    s=start(d[k])
    if scale(d[k]) is None: return False
    F=[];R=[]
    for e,kd,l,r,j,n in rows:
        if e>-inf or kd=="unk": return False
        if kd=="at":
            if j==k or not l>s: return False
            R.append((l,n))
        elif kd=="run":
            if not l>s: return False
            R.append((l,n))
        elif j==k:
            if not(l<=s<r<inf): return False
            F.append((r,n))
        else:
            if not(s<l<r): return False
            R.append((l,n))
    if not F or not R: return False
    y=np.log if scale(d[k])=="log" else (lambda v:v)
    m=lambda A:sum(n*y(a) for a,n in A)/sum(n for a,n in A)
    return m(F)<=m(R)+1e-12 and len({a for a,_ in F+R})>1
def p4(rows,d,k):
    s=start(d[k])
    if d[k] not in RATE: return False
    for e,kd,l,r,j,n in rows:
        if kd not in("win","unk") or (kd=="win" and j!=k) or not(l<r and s<r) or max(e,s)!=max(l,s): return False
    return any(r[1]=="win" or r[3]<inf for r in rows)
def p26(rows,d,k):
    j=1-k
    if not gathers(d[k]): return False
    own=[r for r in rows if r[1]=="win" and r[4]==k]
    if not own: return False
    L,R=own[0][2],own[0][3]
    if R==inf: return False
    for e,kd,l,r,i,n in rows:
        if e>-inf: return False
        ok=(kd=="at" and i==j and l<=L) or (kd=="run" and l<=L) or (kd=="win" and ((l,r)==(L,R) or (i==j and l<r<=L))) or (kd=="unk" and (l,r)==(L,R))
        if not ok: return False
    return True
def t1(rows,d):
    sc={scale(x) for x in d}
    if len(sc)>1 or None in sc: return False
    s=start(d[0]); lo=[s];hi=[inf];says=False
    for e,kd,l,r,j,n in rows:
        if e>-inf or kd=="at": return False
        if kd=="run": lo.append(l); says|=l>s
        else: lo.append(l);hi.append(r); says|=l>s or r<inf
    return max(lo)<min(hi) and says
def look(rows,d,one):
    if any(r[0]>-inf or r[1]=="at" for r in rows): return False
    if not all(any(r[1]=="win" and r[4]==k for r in rows) for k in range(len(d))): return False
    W=[r for r in rows if r[1]!="run"]; tau=W[0][3]
    if tau==inf or any(r[3]!=tau for r in W) or any(r[2]!=tau for r in rows if r[1]=="run"): return False
    if any(start(x)>=tau for x in d): return False
    if one==2: return all(r[2]<=start(x) for r in W for x in d)
    sg=W[0][2]
    if sg==-inf or any(r[2]!=sg for r in W): return False
    early=[x for x in d if start(x)<sg]
    return bool(early) and all(scale(x) for x in early)
def data(rows):
    x=[];c=[];e=[];n=[];en=[]
    for a,kd,l,r,j,w in rows:
        n.append(w);en.append(a);e.append(None if kd in("run","unk") else "ab"[j])
        if kd=="at":x.append((l,l));c.append(0)
        elif kd=="run":x.append((l,l));c.append(1)
        elif l==-inf:x.append((r,r));c.append(-1)
        else:x.append((l,r));c.append(2)
    return np.array(x,float),np.array(c),np.array(n,float),np.array(e,object),(np.array(en) if any(v>-inf for v in en) else None)
cnt=collections.Counter(); bad=[]
for rep in range(150000):
    fam=[LOG,AGE,RATE,OTHER,LOG+AGE+RATE+OTHER][rng.integers(5)]
    d=[str(rng.choice(fam)) for _ in range(2)] if rng.random()<.6 else [str(rng.choice(LOG+AGE+RATE+OTHER)) for _ in range(2)]
    late=rng.random()<.2; top=int(rng.integers(2,5)); neg=any(x in AGE for x in d) and rng.random()<.3
    rows=[]
    for _ in range(rng.integers(2,6)):
        kd=str(rng.choice(["at","run","win","win","win","unk"])); j=int(rng.integers(2)); a,b=np.sort(rng.choice(np.arange(1,top+2),2,replace=False)).astype(float)
        if neg:a-=2;b-=2
        ent=-inf
        if kd in("win","unk") and rng.random()<.5: a=-inf
        if late and rng.random()<.5: ent=a if a>-inf else -inf
        if late and kd in("win","unk") and rng.random()<.5 and b>1: ent=b-1.; a=max(a,ent)
        rows.append((ent,kd,a,b if kd in("win","unk") else a,j,int(rng.integers(1,4))))
    if not all(any(r[1] in("at","win") and r[4]==k for r in rows) for k in(0,1)): continue
    # data that the families can have at all
    ok=True
    for e,kd,l,r,j,n in rows:
        if kd=="at" and l<=start(d[j]): ok=False
        if kd=="win" and r<=start(d[j]): ok=False
        if kd=="unk" and all(r<=start(x) for x in d): ok=False
        if kd=="run" and l<=e: ok=False
    if not ok: continue
    x,c,n,e,en=data(rows)
    try: got=_alone.refusal([getattr(sp,z) for z in d],["a","b"],x,c,n,e,en)
    except Exception as ex: cnt["error "+str(ex)[:60]]+=1; continue
    hyp={}
    for k in(0,1):
        s0=start(d[k])
        # a cause gives no chance to ages before its support: its own windows can be read from there
        own=[(e,kd,max(l,s0) if kd=='win' and j==k else l,r,j,n) for e,kd,l,r,j,n in rows]
        allc=[(e if e>s0 else -inf,kd,max(l,s0) if kd in('win','unk') and r>s0 else l,r,j,n) for e,kd,l,r,j,n in rows]
        for nm,p in(("20.2 from the support",p2),("20.3 from the support",p3),("26 from the support",p26)):
            if p(own,d,k): hyp.setdefault('z'+nm,1)
        if p26(allc,d,k): hyp.setdefault('zz26, others from the support too',1)
        for nm,p in(("20.1",p1),("20.2",p2),("20.3",p3),("20.4",p4),("26",p26)):
            if p(rows,d,k): hyp[nm]=1
    if t1(rows,d): hyp["25.1"]=1
    two=look(rows,d,2)
    if two: hyp["25.2 none" if not any(r[1]=="run" for r in rows) else "25.2 many"]=1
    if look(rows,d,3): hyp["25.3"]=1
    single="25.2 many" in hyp and all(z in RATE for z in d)
    if single: del hyp["25.2 many"]
    if got and not hyp: cnt["REFUSED, no theorem"]+=1; bad.append((d,rows,got[:60]))
    elif got: cnt["refused, "+"/".join(sorted(hyp)[:1])]+=1
    elif hyp: cnt["not refused: "+"/".join(sorted(hyp))]+=1
    else: cnt["neither"]+=1
for k,v in sorted(cnt.items()): print(v,k)
for b in bad[:20]: print(b)
