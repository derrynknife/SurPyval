# each verdict against its theorem by brute force: closed sets, gaps, on small structures
import numpy as np, itertools, sys, time, collections
from surpyval.univariate.nonparametric import _npmle_proof as N, _turnbull_npmle as T
rng=np.random.default_rng(int(sys.argv[1])); t0=time.time(); C=collections.Counter(); bad=0
def reduce(R):
    K=max(r[3] for r in R)+1; held=[k for k in range(K) if any(a<=k<=b for a,b,_,_ in R)]; ix={k:i for i,k in enumerate(held)}
    return [(frozenset(ix[k] for k in range(a,b+1) if k in ix),frozenset(ix[k] for k in range(c,d+1) if k in ix)) for a,b,c,d in R],len(held)
def E(S,at):  # Theorem 9's condition on the pieces `at`: every closed set that is not empty meets every window
    at=sorted(at)
    for m in range(1,1<<len(at)):
        A={at[i] for i in range(len(at)) if m>>i&1}
        if all((not(w&A)) or (s&A) for s,w in S) and any(not(w&A) for s,w in S): return False
    return True
def blocks(S,K):
    left=set(range(K)); out=[]
    while left:
        b={min(left)}
        while True:
            n=set(b).union(*[w for s,w in S if w&b])
            if n==b: break
            b=n
        out.append(b); left-=b
    return out
def one(S,b):  # Theorem 10, windows open to the right
    b=sorted(b); W=[min(w) for s,w in S]; A=[min(s) for s,w in S]; B=[max(s) for s,w in S]; ws,as_=max(W),max(A)
    gaps=[k for k in b if k<ws and all(a<=k for a,w in zip(A,W) if w<=k)]
    if any(a<=k<=e and e<as_ for k in gaps for a,e in zip(A,B)): return T.DOES_NOT_EXIST
    return T.NOT_UNIQUE if gaps else T.EXISTS
while time.time()-t0<50:
    K=int(rng.integers(2,8)); n=int(rng.integers(1,7)); mode=rng.integers(4); R=[]
    for _ in range(n):
        c,d=np.sort(rng.integers(0,K,2)); 
        if mode==0: d=K-1
        if mode==1: c=0
        a,b=np.sort(rng.integers(c,d+1,2)); 
        if mode==2: b=a
        R.append((a,b,c,d))
    lo,hi,wl,wh=np.array(R).T; v=T.npmle_existence(lo,hi,wl,wh,np.ones(n),K)[0]
    S,k=reduce(R); bl=blocks(S,k); sev={T.EXISTS:0,T.NOT_UNIQUE:1,T.UNDETERMINED:2,T.DOES_NOT_EXIST:3}; want=T.EXISTS
    for b in bl:
        s=[(x,w) for x,w in S if w&b]
        if all(max(w)==max(b) for _,w in s): r=one(s,b)
        elif all(min(w)==min(b) for _,w in s): r=one([(frozenset(-i for i in x),frozenset(-i for i in w)) for x,w in s],{-i for i in b})
        elif E(s,b): r=T.EXISTS
        elif all(len(x)==1 for x,_ in s): r=T.DOES_NOT_EXIST
        else: r=T.UNDETERMINED
        if sev[r]>sev[want]: want=r
    if want==T.EXISTS and len(bl)>1: want=T.NOT_UNIQUE
    C[want,v]+=1
    if want!=v and not (want==T.UNDETERMINED and v==T.DOES_NOT_EXIST): bad+=1; print(R,want,v)
print(dict(C),"different",bad)
