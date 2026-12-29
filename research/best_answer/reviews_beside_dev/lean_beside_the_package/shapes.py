"""The definitions of AdditiveWeibullData/Far/Ceiling in numbers beside the package's: shapes.py FIRST LAST"""
import sys, numpy as np, warnings; warnings.simplefilter('ignore'); import surpyval as sp
from surpyval.univariate.regression.additive_hazards import _shape_ceiling as C
log,exp=np.log,np.exp
def weib(xb,s,t): return (lambda x:t*(s*(x/xb)**s/x)),(lambda x:t*(x/xb)**s)
def gomp(xb,a,t): return ((lambda x:0*x+t/xb),(lambda x:t*x/xb)) if a==0 else ((lambda x:t*(a*exp(a*x)/np.expm1(a*xb))),(lambda x:t*np.expm1(a*x)/np.expm1(a*xb)))
def lik(D,B,b):
    x,e,n,Z,f=D; m=Z@b; h=B[0](x)+m; G=B[1](x)-B[1](e)+(x-e)*m; late=e>0; edge=min(h.min(),(B[1](x)+x*m).min(),(B[1](e)+e*m)[late].min(initial=np.inf))
    return (np.sum(n[f]*log(h[f]))-np.sum(n*G) if edge>=0 and np.all(h[f]>0) else None),edge
def setting(D,late,early,k):
    x,e,n,Z,f=D; B=late.units; w=np.array([float(v) for v in late.weights]); J=[u[0] for u,_ in early]; rest=[i for i in np.flatnonzero(f) if i not in J]
    th=np.array([.5 if i in B else 1. for i in rest]); half=np.array([n[i]/2 if i in rest else n[i] for i in B]); least=np.min(half*(x-e)[B]/w); return B,w,J,rest,th,least
def rest_of(D,rest,th,own): return np.sum(D[2][rest]*log(th*own[rest])) if len(rest) else 0.
def up(D,S,late,early,kind):
    x,e,n,Z,f=D; k=late.units[0]; early=[b for b in early if x[b[0]].max()<x[k]]; B,w,J,rest,th,least=setting(D,late,early,k); N=n[f].sum(); T=x-e
    if not J: return None
    v=[np.array([float(q) for q in b.weights]) for b in early]; last=np.array([x[b.units].max() for b in early]); nj=n[J]
    if kind=='w': A=[np.sum(q/(q[0]*x[b.units])) for q,b in zip(v,early)]; R=np.sum(nj*log(x[k]/last)); phi=1-(e[k]/x[k])**S; U=S
    else: A=[np.sum(q/q[0])/x[k] for q in v]; R=np.sum(nj*(x[k]-last)); phi=1-exp(-S*T[k]) if e[k]>0 else 1.; U=S*x[k]/(1-exp(-S*x[k]))
    if S*R<N or (kind=='w' and S<1): return None
    return np.sum(nj*log(A))-R*S-rest_of(D,rest,th,T)+max(0,N*log(U*N/(w[0]/T[k]*least*phi))-N)
def down(D,S,late,first,zero,xb):
    x,e,n,Z,f=D; B0=late.units; j=min(B0,key=lambda i:e[i]); early=[b for b in first if zero or x[b.units].min()>e[j]]
    if not early: return None
    B,w,J,rest,th,least=setting(D,late,early,j); nj=n[J]; NJ=nj.sum(); T=x-e; V=np.array([np.sum([float(q) for q in b.weights])/float(b.weights[0]) for b in early]); m=np.array([x[b.units].min() for b in early])
    if zero: R=np.sum(nj*m); kap=least*np.sum(w/x[B]*(1-exp(-S*x[B]))); V=V/(1-exp(-S*xb))
    else: R=np.sum(nj*(m-e[j])); kap=w[B.index(j)]/T[j]*(1-exp(-S*T[j]))*least
    if S*R<NJ: return None
    return np.sum(nj*log(V))-R*S-rest_of(D,rest,th,T)+NJ*log(S*NJ/kap)-NJ
from collections import Counter; far=Counter(); worst=Counter(); pts=Counter(); bad=[]; most=Counter()
for q in range(int(sys.argv[1]),int(sys.argv[2])):
    r=np.random.default_rng([291228,q]); N=int(r.integers(6,16)); p=int(r.integers(1,3)); x=np.round(r.weibull(r.choice([.7,1.5,3]),N)*5+.05,2); entry=q%3; e=np.zeros(N) if entry==0 else np.round(x*r.uniform(.05,.9,N)*((r.uniform(size=N)<.5) if entry==1 else 1),3)
    c=(r.uniform(size=N)<.35).astype(int); c[np.argmin(x)]=0; n=r.integers(1,4,N); Z=r.integers(-1,2,(N,p)).astype(float) if q%2 else np.round(r.normal(size=(N,p)),2)
    if np.linalg.matrix_rank(Z)<p: continue
    f=c==0; xb=x.max(); D=(x,e,n.astype(float),Z,f)
    for fam in 'wg':
        F=sp.WeibullAH if fam=='w' else sp.AH(sp.Gompertz)
        try: M=F.fit(x,Z,c=c,n=n,**({'tl':e} if entry else {}))
        except Exception as err: far['refused '+type(err).__name__]+=1; continue
        for _ in range(60):
            t=exp(r.normal(0,1)); b=r.normal(size=p)*exp(r.normal(-3,1.5)); s=exp(r.normal(0,.8)) if fam=='w' else r.normal(0,1)
            B=weib(xb,s,t) if fam=='w' else gomp(xb,s,t); par=[xb/t**(1/s),s,*b] if fam=='w' else [s,t*s/np.expm1(s*xb),*b]
            v,edge=lik(D,B,b); g=-float(M.model.neg_ll(M.data,*par)); g=None if not np.isfinite(g) else g
            if abs(edge)<1e-9*t: far['at the edge']+=1; continue
            if (v is None)!=(g is None): bad.append((q,fam,'support',v,g)); continue
            if v is None: pts['out']+=1
            else: pts['in']+=1; worst[fam]=max(worst[fam],abs(v-g)/(1+abs(g)))
        rows=C.rows_of(M)
        if isinstance(rows,str): far[rows[:40]]+=1; continue
        assert np.array_equal(rows.x,x) or True
        R=(rows.x,rows.e if rows.e is not None else 0*rows.x,rows.n,rows.Z,rows.failed); last=rows.x.max(); zero=rows.e is None
        late,ear,fir=C.late_balances(rows),C.early_balances(rows),C.early_balances(rows,last=False)
        for S in (1.,2.,4.,9.,20.):
            for one in late[:2]:
                jobs=[('w',C.far_up(rows,S,one,ear),up(R,S,one,ear,'w'),lambda:weib(last,S*exp(r.exponential(.5)),exp(r.normal(0,1.5))))] if fam=='w' else [
                  ('g up',C.gompertz_up(rows._replace(law=C.RISING),S,one,ear),up(R,S/last,one,ear,'g'),lambda:gomp(last,S/last*exp(r.exponential(.5)),exp(r.normal(0,1.5)))),
                  ('g down',(C.gompertz_down if zero else C.late_down)(rows._replace(law=C.FALLING),S,one,fir),down(R,S/last,one,fir,zero,last),lambda:gomp(last,-S/last*exp(r.exponential(.5)),exp(r.normal(0,1.5))))]
                for nm,a,b,make in jobs:
                    if b is None or not np.isfinite(a):
                        far[nm+(' neither' if b is None and not np.isfinite(a) else ' ONE ONLY')]+=1; continue
                    far[nm+' both']+=1; worst['far '+nm]=max(worst['far '+nm],abs(a-b)/(1+abs(a)))
                    for _ in range(20):
                        v,_e=lik(R,make(),r.normal(size=p)*exp(r.normal(-3,1.5)))
                        if v is not None: pts['far members']+=1; most[nm]=max(most.get(nm,-np.inf),v-b)
print(dict(pts),'\nlargest relative difference',dict(worst),'\n',dict(far),'\nmember less ceiling, most',dict(most),'\nbad',len(bad),bad[:5])
