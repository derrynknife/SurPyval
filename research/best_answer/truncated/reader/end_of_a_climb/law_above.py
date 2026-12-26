"""At the points where the slope is on the wrong side (runs2.py): is there a law
above the flat ceiling all the same?  L(k0, t) at the k0 of the code, t = b^2,
60 digits, against the exact top's value."""
from public import *
r=np.random.default_rng([0,74]); h=10.**-r.uniform(5.8,6.4); m=int(r.integers(1,4)); a=(r.integers(0,5)/10,r.integers(1,5)/10,r.integers(0,4)/10,r.integers(1,3)/10)
S,f,_=make(h,m,*a,.87307519); k=W._flat_probit(S)[1]; ex=S.exact
X=[[M(float(v)) for v in x] for x in S.X]; s=[M(float(v)) for v in S.s]; l=[M(float(v)) for v in S.l]
flat=lambda k:sum((mp.log(X[i][0]*k[0]+X[i][1]*k[1]) if ex[i] else 0)-(s[i]-l[i])*(X[i][0]*k[0]+X[i][1]*k[1]) for i in range(len(s)))
k0=[M(float(v)) for v in k]; q=mp.matrix(k0)
for _ in range(40):
    g=mp.zeros(2,1);H=mp.zeros(2,2)
    for i in range(len(s)):
        e=X[i][0]*q[0]+X[i][1]*q[1]; d=(1/e if ex[i] else 0)-(s[i]-l[i])
        for u in range(2):
            g[u]+=d*X[i][u]
            if ex[i]:
                for v in range(2): H[u,v]+=X[i][u]*X[i][v]/e**2
    q+=mp.lu_solve(H,g)
print("missing gain at k0",mp.nstr(flat(q)-flat(k0),4))
lS=lambda u: mp.log(mp.erfc(u/mp.sqrt(2))/2)
def L(b,k):
    v=M(0)
    for i in range(len(s)):
        e=(X[i][0]*k[0]+X[i][1]*k[1])/b; v+=((mp.log(b)-(e+b*s[i])**2/2-mp.log(2*mp.pi)/2) if ex[i] else lS(e+b*s[i]))-lS(e+b*l[i])
    return v
for b in ("1e-8","1e-7","1e-6","1e-5","1e-4","1e-3"): print("b",b,"above the ceiling: from k0",mp.nstr(L(M(b),k0)-flat(q),4)," from the exact top",mp.nstr(L(M(b),q)-flat(q),4))
