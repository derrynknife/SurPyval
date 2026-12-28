"""New sets for the rule "3 failures in every part, shapes at most 50". Written, and committed, before the first of them was drawn.

12 sets: four kinds of truth, each with 10 (or 20), 40 and 80 failures; the seed of set k is 9000 + k.
What counts as right is fixed here too. Distance: the largest difference between the shares failed by the peak and by the truth, over all ages.
- Two parts: right if the peak kept is no more than 0.02 further from the truth than the nearest of all peaks known.
- One Weibull: right if the peak kept gains less than 3 in log-likelihood on one Weibull (its three numbers more, as AIC counts), or none is kept.
The boxes: eps 0.1, at most 10 million. Where they stop at a point, a climb from there; a higher peak that obeys the rule is the new one.
"""
import sys,time; sys.path.insert(0,"../search")
import numpy as np, breakA as K, runhp as H, rules as U, fast as F
from scipy.optimize import minimize_scalar
KINDS={"apart":[(30,2.5,.5),(150,4,.5)],"close":[(40,2,.5),(80,3.5,.5)],"early":[(10,.9,.2),(120,3.5,.8)],"one":[(60,2.2,1.)]}
SETS=[(kind,N) for kind in KINDS for N in ((20,40,80) if kind=="early" else (10,40,80))]
R0,B0=3.,50.
def draw(k):
    kind,N=SETS[k]; r=np.random.default_rng(9000+k); P=KINDS[kind]; n1=round(P[0][2]*N); x=np.concatenate([a*(-np.log(r.random(m)))**(1/b) for (a,b,_),m in zip(P,(n1,N-n1))])
    return np.unique(np.log(np.round(x,2))),P
def one(y):
    f=lambda lb:-(len(y)*lb+np.exp(lb)*(y-y.max()).sum()-len(y)*np.log(np.exp(np.exp(lb)*(y-y.max())).mean())-len(y)); return -minimize_scalar(f,bounds=(-4,7),method="bounded",options=dict(xatol=1e-9)).fun
if __name__=="__main__":
    ok=lambda p:len(y)*min(q[2] for q in U.desc(p))>=R0 and max(q[1] for q in U.desc(p))<=B0
    for k in map(int,sys.argv[1:] or range(len(SETS))):
        y,P=draw(k); N=len(y); T=U.cdf(P); dist=lambda p:np.abs(U.cdf(U.desc(p))-T).max(); n=np.ones(N); run=np.zeros(N,bool)
        A=dict(U.allpeaks(y)); t0=time.time(); found=0
        while True:
            B=[v for v in A if ok(A[v])]; V=max(B) if B else -1e9; s,t,o=F.prove(y,V+.1,R0/N,B0,1e7)
            if s>0: break
            w=min(max(o[9],1e-6),1-1e-6); v=K.polish(np.array([np.log(w/(1-w)),o[6],o[5],o[8],o[7]]),y,n,run)
            if v and ok(v[1]) and -v[0]>V+1e-6: A[-v[0]]=v[1]; found+=1; continue
            break
        L1=one(y); near=min(dist(p) for p in A.values()); top=max(A); txt=lambda p:" + ".join("%.2f W(%.0f, %.1f)"%(w,a,b) for a,b,w in U.desc(p))
        kind=SETS[k][0]; d=dist(A[V]) if B else np.nan; right=(not B or V-L1<3) if kind=="one" else bool(B) and d<=near+.02
        print("| %d | %s, %d | %s | %s | %.3f | %.3f | %.3f | %.1f | %s | %s | %.1f |"%(k,kind,N,txt(A[top]) if top!=V else "the same",txt(A[V]) if B else "none",dist(A[top]),d,near,V-L1 if B else np.nan,"yes" if right else "NO","done"+(", %d higher found"%found if found else "") if s>0 else "not done",time.time()-t0),flush=True)
