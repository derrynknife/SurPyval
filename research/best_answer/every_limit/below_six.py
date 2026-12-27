from nl import *
def draw(seed,j):
    rng=np.random.default_rng([seed,j]); D=[]; kind=rng.integers(4); EX=rng.integers(0,2)
    for i in range(rng.integers(4,7)):
        z=float(rng.integers(0,3)); g=sorted(rng.choice(np.arange(1,9),4,replace=False)/4.)
        l=g[0] if kind==0 or rng.random()<.5 else -inf; r=g[3] if kind==1 or rng.random()<.5 else inf
        t=rng.integers(EX,4); s,e=[(g[1],)*2,(g[1],r),(l,g[2]),(g[1],g[2])][t]
        D.append((np.array([1.,z]),l,s,e,r,float(rng.integers(1,4))))
    return D
if __name__=="__main__":
    C=Counter(); rng=np.random.default_rng(4)
    def along(law,D,verbose=None):
        for T,kp in steep(D):
            o=best(lambda t:sum(n*lF(law,d*(x@t)) for x,n,d in T),[rng.normal(0,2,2) for _ in range(5)]) if T else (0.,np.zeros(2))
            if np.abs(o[1]).max()>25: C['sup far']+=1; continue
            v=[ll(law,o[1]+B*kp,B,D) for B in (40,200,1500)]; ok=abs(v[-1]-o[0])<1e-2; C[law,'reached' if ok else 'NOT']+=1
            if verbose or not ok: print(law,verbose,o[0],v)
    for s,j in ((1,67),(2,27),(2,40),(2,101),(2,176),(2,194)): 
        D=draw(s,j); S=[(sum(n for _ in [0]) if 0 else 0) for n in ()]; along('l',D,(s,j))
    for j in range(150):
        D=draw(31,j)
        if len({d[0][1] for d in D})>1 and rule(D) and not any(d[2]==d[3] for d in D):
            for law in 'ln': along(law,D)
    print(C)
