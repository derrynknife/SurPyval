"""Units found failed, intervals, windows and units alive after the last failure: where gathers_last says
"no highest point", the likelihood along Theorem A11's path, in 1200 digits. Seeds 1 to 3."""
import sys, collections, numpy as np, mpmath as mp
from types import SimpleNamespace as S
import surpyval as sp
WeibullAH=sp.WeibullAH; LogLogisticAH=sp.AH(sp.LogLogistic)
from surpyval.univariate.regression.additive_hazards import _earlier_ridge as E, _ridge as R
mp.mp.dps=1200
rng=np.random.default_rng(int(sys.argv[1])); N=int(sys.argv[2]); seen=collections.Counter(); shown=0
def H0(kind,x,A,s):
    v=(mp.mpf(x)/A)**s; return v if kind=="W" else mp.log(1+v)
def h0(kind,x,A,s):
    v=(mp.mpf(x)/A)**s; return s*v/x if kind=="W" else s*v/x/(1+v)
def ll(kind,d,D,A,lifts,s):
    b=[mp.mpf(float(v)) for v in d]
    for r,u in lifts:
        g=H0(kind,r,A,s)/r; b=[p+g*mp.mpf(int(round(q))) for p,q in zip(b,u)]
    dot=lambda z: sum(p*int(q) for p,q in zip(b,z))
    H=lambda x,z: H0(kind,x,A,s)+x*dot(z)
    h=lambda x,z: h0(kind,x,A,s)+dot(z)
    out=mp.mpf(0)
    def seen_at(x,z):
        if H(x,z)<-mp.mpf(10)**-12 or h(x,z)<-mp.mpf(10)**-12: raise ValueError("below 0")
    for x,z in zip(D.x_o,D.Z_o): seen_at(x,z); out+=mp.log(h(x,z))-H(x,z)
    for x,z in zip(D.x_r,D.Z_r): seen_at(x,z); out-=H(x,z)
    for x,z in zip(D.x_l,D.Z_l): seen_at(x,z); out+=mp.log(1-mp.exp(-H(x,z)))
    for l,r,z in zip(D.x_il,D.x_ir,D.Z_i): seen_at(l,z); seen_at(r,z); out+=mp.log(mp.exp(-H(l,z))-mp.exp(-H(r,z)))
    for l,r,z in zip(D.x_tl,D.x_tr,D.Z_t):
        hi=mp.exp(-H(l,z)) if np.isfinite(l) else 1; lo=mp.exp(-H(r,z)) if np.isfinite(r) else 0
        out-=mp.log(hi-lo)
    return out
for _ in range(N):
    p=int(rng.integers(1,4)); m=int(rng.integers(4,9)); kind=rng.choice(["W","L"])
    Z=rng.choice([0,0,1,1,2,-1],size=(m,p)).astype(float); rows=collections.defaultdict(list); t=np.full((m,2),[-np.inf,np.inf]); mask=np.zeros(m,bool)
    for j in range(m):
        k=rng.choice(["o","o","o","r","r","l","i"]); x=int(rng.integers(4,13)); y=x+int(rng.integers(1,6))
        if k=="i": rows["i"].append((x,y,j)); mask[j]=True
        else: rows[k].append((x,j))
        if rng.random()<.2 and k!="l": t[j]=[int(rng.integers(1,4)), y+int(rng.integers(0,3)) if rng.random()<.5 else np.inf]
    if not rows["o"]: continue
    a=lambda k,c: np.array([v[c] for v in rows[k]],float); ix=lambda k: np.array([v[-1] for v in rows[k]],int)
    w=np.flatnonzero(np.isfinite(t).any(1))
    D=S(Z=Z,t=t,mask_i=mask,x_o=a("o",0),Z_o=Z[ix("o")],n_o=np.ones(len(rows["o"])),x_r=a("r",0),Z_r=Z[ix("r")],n_r=np.ones(len(rows["r"])),
        x_l=a("l",0),Z_l=Z[ix("l")],n_l=np.ones(len(rows["l"])),x_il=a("i",0),x_ir=a("i",1),Z_i=Z[ix("i")],n_i=np.ones(len(rows["i"])),
        x_tl=t[w,0],x_tr=t[w,1],Z_t=Z[w],n_t=np.ones(len(w)))
    F=WeibullAH if kind=="W" else LogLogisticAH
    r=R.find_ridge(F,D,np.r_[8.,2.,np.zeros(p)],set())
    if r is None: seen["no ridge"]+=1; continue
    g=E.gathers_last(D,0.,r,list(range(p))); has=bool(len(D.x_l)+len(D.x_il)+np.isfinite(D.x_tr).sum())
    key=(kind,"none" if g else "not shown","late" if r.lifts else "-","dead" if has else "-")
    if g:
        L=E._exact_lifts(D,0.,r,list(range(p)))
        if any(abs(q-round(q))>1e-12 for _,u in L for q in u): seen["fractions, skipped"]+=1; continue
        pos,sig=R._signs(D,r.x_star,0.,L); d=R._feasible(pos,sig,r.coef,list(range(p)))
        d=d*0.01/max(1e-12,np.abs(d).max()); A=r.x_star
        try:
            v=[ll(kind,d,D,A,L,s) for s in (100,400,1600)]
            ok=v[2]>v[1]>v[0] or (v[2]-v[1]>1)
            key+=("rises" if ok and v[2]-v[1]>mp.mpf("1.2") else "DOES NOT",)
        except ValueError as e: key+=(str(e),); v=None
        lone=[(x,z) for x,z in list(zip(D.x_l,D.Z_l))+list(zip(D.x_ir,D.Z_i)) if any((np.asarray(z)@u)>0 and x<=A for _,u in L)]
        for x,z in lone:
            if not z@d>0: seen["condition 2 not met at a dead time before A, u'Z > 0"]+=1; break
        if key[-1]!="rises" and shown<3: shown+=1; print(key,vars(D),L,d,v)
    seen[key]+=1
for k,v in sorted(seen.items(),key=str): print(v,k)
