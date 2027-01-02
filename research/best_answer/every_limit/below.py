from lim import *
import re
EX=int(sys.argv[2]) if len(sys.argv)>2 else 1
def draw(seed,j):
    rng=np.random.default_rng([seed,j]); kind=rng.integers(3); D=[]
    for i in range(rng.integers(4,8)):
        z=float(rng.integers(0,3)); g=sorted(rng.choice(np.arange(1,9),4,replace=False)/4.)
        l=g[0] if (kind==0 or rng.random()<.4) else -inf
        r=g[3] if rng.random()<.5 else inf
        t=rng.integers(EX,4)
        if t==1: s,e=g[1],r
        elif t==2: s,e=l,g[2]
        else: s,e=g[1],g[2]
        D.append((np.array([1.,z]),l,s,e,r,float(rng.integers(1,4))))
    return D
def sup_all(D,rays):
    """best limit per way; rays: only ways whose equalities leave no room"""
    rng=np.random.default_rng(5); p=len(D[0][0]); V={}
    for a in limits(D,rng,5): V[a[0],tuple(a[1])]=a[2]
    return V
if __name__=='__main__':
    bad=[]
    for j in range(250):
        D=draw(14,j)
        if len({d[0][1] for d in D})<2 or not rule(D): continue
        rng=np.random.default_rng(j); S=steep(D)
        L=[(best(lambda t:steep_val(T,t),[rng.normal(0,2,2) for _ in range(5)]) if T else (0.,np.zeros(2)))+(T,kp) for T,kp in S]
        top=max(L,key=lambda a:a[0]); lim=max(a[2] for a in limits(D,rng)) if limits(D,rng) else -inf
        # climb: along the steep way, ever larger b
        v=[ll(top[1]+B*top[3]+np.r_[np.log(B),0],B,D) for B in (40,400,1000)]
        m,x=best(lambda t:ll(t[:2],np.exp(np.clip(t[2],-25,6)),D),[np.r_[rng.normal(0,3,2),rng.normal(0,1.5)] for _ in range(14)])
        Ls=max(top[0],lim)
        if m<Ls-1e-3 and v[0]<Ls-1e-3: bad.append(j); print(j,'search',m,'limit',Ls,'steep',top[0],'other',lim,'along the way',v,'gamma',-top[3],[(d[0][1],*map(float,d[1:])) for d in D],flush=True)
    print(bad)
