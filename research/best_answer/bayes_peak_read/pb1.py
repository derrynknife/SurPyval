# find_mode by the old and the new rule: random peaks (some at 0 or beside it), heights 0 to 1e9, scales right or far off, normal and skewed. seeds first
import sys,numpy as np,collections,warnings; warnings.simplefilter("ignore")
from surpyval.bayes.engines import grid as G
C=collections.Counter(); bad=[]; real=G._scaled_search
def run(rule,lp,st,un):
    calls=[]
    def spy(*a):
        r=real(*a); calls.append(r); return r
    G._scaled_search=spy
    try: r=G.find_mode(lp,st,un)
    finally: G._scaled_search=real
    if rule=="old" and len(calls)==2: return (calls[1] if calls[1][2]>=calls[0][2] else calls[0]),calls
    return r,calls
W=0
for s in range(int(sys.argv[1])):
    r=np.random.default_rng([129,s]); d=int(r.integers(1,4)); sd=10**r.uniform(-4,4,d); at=r.choice([0,1,2],d); peak=np.where(at==0,0.,np.where(at==1,sd*10**r.uniform(-14,-6,d),sd*r.normal(size=d)*10**r.uniform(0,3)))
    h=float(r.choice([0,-1e-8,-13.3,-1e3,-1e6,-1e9,1e4])); A=r.normal(size=(d,d)); Q=A@A.T+np.eye(d); q=np.sqrt(np.diag(np.linalg.inv(Q))); Q=Q*q[:,None]*q[None,:]; sk=r.random()<.4; ped=r.random()<.3
    def lp(x):
        z=(np.atleast_2d(x)-peak)/sd; o=h-.5*np.einsum("ij,jk,ik->i",z,Q,z)
        if sk: o=o-(np.exp(.5*z)-1-.5*z).sum(1)
        return np.where(np.all(np.abs(z)<40,axis=1),o,-np.inf) if ped else o
    H=Q+(.25*np.eye(d) if sk else 0); true=np.sqrt(np.diag(np.linalg.inv(H)))*sd
    un=sd*np.where(r.random(d)<.4,1.,10**r.uniform(-9,9,d)); st=[peak+sd*r.normal(size=d)*r.choice([0,1.])]
    try: (n,cn),(o,_)=run("new",lp,st,un),run("old",lp,st,un)
    except Exception as e: C[type(e).__name__]+=1; continue
    if len(cn)<2: C["one search"]+=1; continue
    e=lambda c: np.max(np.abs(np.log(np.sqrt(np.diag(c[1]))/true)))
    D=(np.max(np.abs((n[0]-peak)/sd)),np.max(np.abs((o[0]-peak)/sd))); en,eo=e(n),e(o); nn,oo=en<.05,eo<.05
    if n is o or np.array_equal(n[1],o[1]): C["same choice, spread "+("right" if nn else "wrong")]+=1
    else:
        C["OTHER choice: new %s, old %s"%("right" if nn else "wrong","right" if oo else "wrong")]+=1
        if not nn and oo or len(bad)<0: bad.append((s,h,peak/sd,un/sd,"new spread",np.sqrt(np.diag(n[1]))/true,"old",np.sqrt(np.diag(o[1]))/true,"heights",n[2]-o[2]))
    if D[0]>D[1]+1e-3: C["new mode further off by >1e-3 sd"]+=1; W=max(W,D[0]-D[1])
print(sys.version[:6],G.__file__); [print(k,v) for k,v in sorted(C.items())]; print("worst mode loss, sd",W); [print(b) for b in bad[:8]]
