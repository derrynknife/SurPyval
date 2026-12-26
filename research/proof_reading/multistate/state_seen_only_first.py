"""Theorem 8's 'none': from random rates the change of its proof lowers no gap's chance and raises the sum. Periods included."""
import sys, numpy as np, collections
from scipy.linalg import expm
from surpyval.multistate import PanelMultiState, TransitionMatrix, _constant_rates as C
from surpyval.multistate.panel import _PanelData
rng=np.random.default_rng(int(sys.argv[1])); cnt=collections.Counter()
MOD=[[("a","b"),("b","c")],[("a","b"),("a","d"),("b","d")],[("a","b"),("b","c"),("c","d"),("b","d")],[("a","b"),("a","c"),("c","b"),("b","d"),("b","e")],[("a","b"),("b","a"),("b","c"),("c","d"),("a","d")]]
for _ in range(int(sys.argv[2])):
    tm=TransitionMatrix(MOD[rng.integers(len(MOD))]); K=tm.n_states; f,to=tm.from_index(),tm.to_index(); cuts=tuple(sorted(rng.choice([1.5,2.5,3.],int(rng.integers(0,3)),replace=False)))
    q0=np.exp(rng.normal(0,1,(len(cuts)+1,f.size))); q0[rng.random(q0.shape)<.1]=0
    def Q(r):
        A=np.zeros((K,K)); A[f,to]=r; A-=np.diag(A.sum(1)); return A
    def P(q,a,b):
        e=np.r_[a,[c for c in cuts if a<c<b],b]; out=np.eye(K)
        for u,v in zip(e[:-1],e[1:]): out=out@expm(Q(q[np.searchsorted(cuts,u,side="right")])*(v-u))
        return out
    X,U,S=[],[],[]; g=np.exp(rng.normal(0,1,(len(cuts)+1,f.size)))
    for u in range(int(rng.integers(1,6))):
        times=np.sort(rng.choice(np.arange(9)/2.,int(rng.integers(2,4)),replace=False)); st=int(rng.choice(np.unique(f)))
        for k,t in enumerate(times):
            if k: 
                p=np.clip(P(g,times[k-1],t)[st],0,None); st=int(rng.choice(K,p=p/p.sum()))
            X.append(t);U.append(u);S.append(st)
    n=len(X); obs=np.eye(K,dtype=bool)[S]
    d=_PanelData(np.array(X),np.array(U),list(range(max(U)+1)),True,[],obs,np.zeros(n,int),np.zeros((n,0)),tm,{}, (),cuts)
    r=C.unseen_state(d)
    if r is None: cnt["not said"]+=1; continue
    r=list(tm.states).index(r); ends=d.intervals()
    ll=lambda q: np.array([np.log(max(P(q,X[e-1],X[e])[S[e-1],S[e]],1e-300)) for e in ends])
    out=np.flatnonzero(f==r); L=ll(q0)
    may=[e for e in ends if S[e] in to[out] and C._reach(tm)[S[e-1],r]]; p=max(np.searchsorted(cuts,X[e]) for e in may)
    best=False; low=np.inf
    for c in (3,30,300,3e3):
        for eps in (1e-2,1e-4,1e-6,1e-9,1e-13,0):
            q=q0.copy(); tot=q[p,out].sum(); sh=q[p,out]/tot if tot>0 else np.ones(out.size)/out.size
            q[p,out]=max(tot*c,c if tot==0 else 0)*((1-eps)*sh+eps/out.size); D=ll(q)-L
            if D.min()>=-1e-12 and D.sum()>0: best=True
    cnt["none, "+("rises" if best else ("chance 0 at the start" if L.min()<-600 else ("NOT RISEN, all below rounding: the rates out times the gap" if q0[p,out].sum()*min(X[e]-X[e-1] for e in may)>20 else "NOT RISEN "+str((S,X,U,cuts,q0.round(3).tolist(),L)))))]+=1
for a in cnt.items(): print(a)
