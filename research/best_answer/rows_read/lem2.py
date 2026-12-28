# Lemma 2: rows together beside rows one by one. Seeds 0-3999 fixed first.
import warnings; warnings.simplefilter("ignore")
import numpy as np, surpyval as sp, collections
inf=np.inf; A=[-inf,1.,2.,3.,4.,inf]
def terms(d):
    C=collections.Counter()
    def add(k,*v):
        for r in zip(*v): C[(k,)+tuple(float(q) for q in r[:-1])]+=float(r[-1])
    add("o",d.x_o,d.n_o) if d.x_o is not None and len(d.x_o) else 0
    add("r",d.x_r,d.n_r); add("l",d.x_l,d.n_l); add("i",d.x_il,d.x_ir,d.n_i); add("t",d.x_tl,d.x_tr,d.n_t) 
    return {k:v for k,v in C.items() if v}
def make(rows,form):
    a,b,c,l,r,n,w=[np.array(v) for v in zip(*rows)]; k=dict(c=c.astype(int),n=n.astype(int))
    if form%2: k["w"]=w
    if form//2==0: k.update(x=np.c_[a,b])
    else: k.update(xl=a,xr=b)
    k.update(t=np.c_[l,r]) if form%3 else k.update(tl=l,tr=r)
    return sp.SurpyvalData(**k)
cnt=collections.Counter(); names=None
for s in range(4000):
    g=np.random.default_rng([96,s]); form=s%4; rows=[]; m=int(g.integers(2,9)); tries=0
    while len(rows)<m:
        c=int(g.choice([-1,0,1,2])); a=g.choice(A[1:-1]); b=a if c!=2 else g.choice(A); a=a if c!=2 else g.choice(A)
        l,r=(g.choice([-inf,1,2]),g.choice([inf,4,3])) if g.random()<.6 else (-inf,inf); row=(a,b,c,l,r,int(g.integers(1,4)),float(g.choice([1.,2.,.5])))
        try: make([row],form); ok=True
        except Exception as e: ok=False
        if ok or (s%4==3 and g.random()<.02): rows.append(row)
        if ok and g.random()<.3 and len(rows)<m: rows.append(row)
    one=[]
    for r_ in rows:
        try: one.append(terms(make([r_],form)))
        except AttributeError: raise
        except Exception: one.append(None)
    try: got=terms(make(rows,form))
    except AttributeError: raise
    except Exception: got=None
    if any(o is None for o in one): cnt["one is refused",got is None]+=1; continue
    if got is None: cnt["REFUSED THOUGH NONE IS"]+=1; print(rows); continue
    tot=collections.Counter()
    for o in one: 
        for k,v in o.items(): tot[k]+=v
    if form%2:
        N=np.array([r[5] for r in rows]); W=np.array([r[6] for r in rows]); k_=N.sum()/(N*W).sum(); tot=collections.Counter()
        for r_,o in zip(rows,one):
            for k,v in o.items(): tot[k]+=v*r_[6]*k_
    cnt[form%2,"same" if {k:round(v,9) for k,v in tot.items()}=={k:round(v,9) for k,v in got.items()} else "OTHERWISE"]+=1
print(cnt)
