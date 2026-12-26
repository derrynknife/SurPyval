"""runs2's data sets through _flat itself: said to rise where the slope falls?
And is there a law above the ceiling all the same (Lemma 3), from the k of the
code?  60 digits.  Tells also the least bend."""
from runs2 import make,best
from runs import *
def L(S,k,b):
    lS=lambda u: mp.log(mp.erfc(u/mp.sqrt(2))/2); v=M(0)
    for i in range(len(S.n)):
        e=sum(M(float(S.X[i,j]))*k[j] for j in range(S.X.shape[1]))/b; s,l=M(float(S.s[i])),M(float(S.l[i]))
        v+=M(float(S.n[i]))*(((mp.log(b)-(e+b*s)**2/2-mp.log(2*mp.pi)/2) if S.exact[i] else lS(e+b*s))-lS(e+b*l))
    return v
def ceiling(S,on,k):
    p=S.X.shape[1]; X=[[M(float(a)) for a in x] for x in S.X]; n,s,l=([M(float(a)) for a in v] for v in (S.n,S.s,S.l)); ex=S.exact; k=mp.matrix([M(float(a)) for a in k])
    for _ in range(60):
        g=mp.zeros(p,1);H=mp.zeros(p,p);v=M(0)
        for i in range(len(n)):
            if not(ex[i] or on[i]): continue
            e=sum(X[i][j]*k[j] for j in range(p)); d=(1/e if ex[i] else 0)-(s[i]-l[i]); v+=n[i]*((mp.log(e) if ex[i] else 0)-(s[i]-l[i])*e)
            for a in range(p):
                g[a]+=n[i]*d*X[i][a]
                if ex[i]:
                    for b in range(p): H[a,b]+=n[i]/e**2*X[i][a]*X[i][b]
        d=mp.lu_solve(H,g); k+=d
        if mp.norm(d)<M(10)**-45: break
    return v
if __name__=="__main__":
    said=wrong=above=0; w_=[]
    for seed in range(200):
        r=np.random.default_rng([seed,78]); h=10.**-r.uniform(4,6.6); m=int(r.integers(1,4)); a=(r.integers(0,5)/10,r.integers(1,5)/10,r.integers(0,4)/10,r.integers(1,3)/10)
        def one(c):
            S,f,_=make(h,m,*a,c); q=best(S)
            if q is None or q[1] is None: return None
            on=(S.X@q[1]>0)&~f
            if not on[~f].all(): return None
            return S,f,q[1],true(S,on,q[1])[0],W._slope(S,"probit",q[1])[0],on
        cs=np.linspace(-.9,.9,13); v=[one(c) for c in cs]; j=[i for i in range(12) if v[i] and v[i+1] and v[i][3]*v[i+1][3]<0]
        if not j: continue
        lo,hi=cs[j[0]],cs[j[0]+1]; sl=v[j[0]][3]
        for _ in range(14):
            c=(lo+hi)/2; o=one(c)
            if o is None: break
            if o[3]*sl>0: lo=c
            else: hi=c
        for c in c+np.linspace(-1e-4,1e-4,9):
            o=one(c)
            if o is None: continue
            S,f,k,t,g,on=o; way=W._flat(S,"probit")
            if way is None or not way.rises: continue
            said+=1
            if t<0:
                wrong+=1; w_.append((g-t,seed,h,t,g)); top=ceiling(S,on,k); kk=[M(float(x)) for x in k]
                above+=any(L(S,kk,M(b))>top for b in ("1e-6","1e-5","1e-4","1e-3"))
    print("said to rise",said,"slope falls",wrong,"of these a law above the ceiling all the same",above)
    for x in sorted(w_,reverse=True)[:4]: print("  off %.2g seed %d h %.2g true %.3g got %.3g"%x)
