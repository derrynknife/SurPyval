# Theorems 16 to 18 (and 17a) by my own programmes against has_maximum; then what each says against the likelihood far out
import sys,time,numpy as np,collections
from scipy.optimize import linprog
from surpyval.univariate.regression.frailty import _inspected_existence as ie
rng=np.random.default_rng([16,int(sys.argv[1])]); t0=time.time(); C=collections.Counter(); bad=[]; n17a=0
def lp(eq,ge,obj):  # maximise obj.v over |v|<=1, eq v=0, ge v>=0
    k=len(obj); r=linprog(-obj,A_eq=np.array(eq) if eq else None,b_eq=np.zeros(len(eq)) if eq else None,A_ub=-np.array(ge) if ge else None,b_ub=np.zeros(len(ge)) if ge else None,bounds=[(-1,1)]*k); return -r.fun
while time.time()-t0<50:
    N=int(rng.integers(2,9)); G=int(rng.integers(1,5)); inv=rng.integers(0,G,N); inv=np.unique(inv,return_inverse=True)[1]; p=int(rng.integers(0,3)); Z=rng.integers(0,3,(N,p)).astype(float); c=rng.choice([0,1,-1,2],N,p=rng.dirichlet([1,1,1,1])); a=rng.integers(1,6,N).astype(float); x=np.c_[a,a]; x[c==2,1]+=rng.integers(1,4,(c==2).sum()); sh=bool(rng.random()<.6); fam=["gamma","lognormal","inverse_gaussian"][rng.integers(3)]; n=np.where(rng.random(N)<.1,0,rng.integers(1,3,N))
    k=n>0
    if not k.any(): continue
    M=np.c_[np.ones(k.sum()),Z[k]]
    if np.linalg.matrix_rank(M)<M.shape[1]: continue
    got,why,th=ie.has_maximum(x,c,n,Z,inv,sh,fam)
    cc,xx,ZZ,g=c[k],x[k],Z[k],inv[k]; y=lambda i,t: np.r_[1,[np.log(t)] if sh else [],ZZ[i]]
    F=[i for i in range(len(cc)) if cc[i]==0]; fl=[(i,y(i,xx[i,0])) for i in range(len(cc)) if cc[i] in(1,2)]; ro=[(i,y(i,xx[i,1])) for i in range(len(cc)) if cc[i] in(-1,2)]; f=[(i,y(i,xx[i,0])) for i in F]
    d=1+sh+p; e=np.zeros(d); shape=[np.eye(d)[1]] if sh else []
    A=np.array([v for _,v in f+fl+ro]); span=np.linalg.matrix_rank(A)==d
    if not span: C["not spanning",str(got)]+=1; continue
    ob=sum([-v for _,v in fl],e)+sum([v for _,v in ro],e)+(np.eye(d)[1] if sh and f else 0); sep=lp([v for _,v in f],[-v for _,v in fl]+[v for _,v in ro]+shape,ob)>1e-7
    cond=not sh or (cc==0).any() or (cc==2).any(); gs=np.unique(g); isf=lambda q:(cc[g==q]==0).any(); held=[q for q in gs if isf(q) or (np.isin(cc[g==q],[1,2]).any() and np.isin(cc[g==q],[-1,2]).any())]
    def gather(rise):
        if not held: return None
        D=d+len(held); up=lambda i,v:np.r_[v,-np.eye(len(held))[held.index(g[i])]]; h=lambda L:[up(i,v) for i,v in L if g[i] in held]; a_,b_,c_=h(f),h(fl),h(ro); s=[np.eye(D)[1]] if sh else []; o=np.zeros(D)
        if rise: return bool(sh) and lp(a_,[-v for v in b_]+c_+s,np.eye(D)[1])>1e-7
        o=sum([-v for v in b_],o)+sum(c_,o)+(np.eye(D)[1] if sh else 0); return lp(a_,[-v for v in b_]+c_+s,o)>1e-7
    if sep: want=(False,16)
    elif not cond: want=(None,0)
    elif fam=="inverse_gaussian": want=(True,18) if all((cc[g==q]!=-1).any() for q in gs) else (None,0)
    else:
        want=(True,17) if held and not gather(False) else (None,0)
        if want[0] is None and held and all(isf(q) for q in held) and not gather(True): n17a+=1
    # (a fit that is only looked at once is not asked further: None there is right too)
    C[str(want),str((got,th))]+=1
    if (got,th)!=want: bad.append((want,(got,th,why),x.tolist(),c.tolist(),n.tolist(),Z.tolist(),inv.tolist(),sh,fam))
for q,v in sorted(C.items()): print(v,*q)
print("answered by 17a and not by the code",n17a); seen=set()
for b in bad:
    if (b[0],b[1][:2]) not in seen: seen.add((b[0],b[1][:2])); print(b)
