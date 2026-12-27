# Corollary 9 against direct search: two groups, every unit late, windows with and without ends
from lim import *; from scipy.optimize import minimize_scalar; from collections import Counter
C=Counter()
for j in range(150):
    rng=np.random.default_rng([909,j]); D=[]
    for g in (0.,1.):
        for i in range(rng.integers(2,5)):
            a=sorted(rng.choice(np.arange(1,12),4,replace=False)/4.); l,r=a[0],(a[3] if rng.random()<.8 else inf)
            t=rng.integers(5); s,e=[(a[1],a[1]),(a[2],a[2]),(a[1],r),(l,a[2]),(a[1],a[2])][t]
            D.append((np.array([1.-g,g]),l,s,e,r,float(rng.integers(1,4))))
    if rule(D) or any(not any(d[0][int(g)]==1 and d[2]>d[1] for d in D) for g in (0,1)): C['skip']+=1; continue
    gs=[[d for d in D if d[0][g]==1] for g in (0,1)]
    def lg(G,m,b): return sum(d[5]*(rare(b,*d[1:5]) if m<-30 else row(m,b,*d[1:5])) for d in G)
    def pg(G,b):
        c=1.5*b; ms=np.linspace(-12,8,81)-c; v=[lg(G,m,b) for m in ms]; k=int(np.argmax(v))
        o=minimize_scalar(lambda m:-lg(G,m,b),bounds=(ms[max(k-1,0)],ms[min(k+1,80)]),method='bounded',options=dict(xatol=1e-9))
        return max(-o.fun,lg(G,-1e9,b))
    def Gg(G,b):
        t=0; m=max(b*d[4] if d[4]<inf else b*d[2] for d in G)
        for _,l,s,e,r,n in G:
            E=lambda v:np.exp(b*v-m)
            t+= -n*(E(s)-E(l)) if r==inf else n*((E(r)+E(l))/2-(E(e)+E(s))/2)
        return t
    bs=np.r_[0.,np.exp(np.linspace(-5,3.5,90))]; P=[sum(pg(G,b) for G in gs) for b in bs]; k=int(np.argmax(P))
    if k==0: pred=False; why='0'
    else:
        o=minimize_scalar(lambda b:-sum(pg(G,b) for G in gs),bounds=(bs[k-1],bs[min(k+1,90)]),method='bounded',options=dict(xatol=1e-9)); b=o.x
        if b<.007: C['close']+=1; continue
        need=[G for G in gs if not any(d[4]==inf and d[3]<inf for d in G)]; q=[Gg(G,b) for G in need]
        if any(abs(v)<1e-4 for v in q): C['close']+=1; continue
        pred=all(v>0 for v in q); why='G'
    Ls=max([a[2] for a in limits(D,rng,4)],default=-inf)
    m,x=best(lambda t:ll(t[:2],np.exp(np.clip(t[2],-25,6)),D),[np.r_[rng.normal(-1,2,2),rng.normal(0,1)] for _ in range(10)])
    true=m>Ls+1e-8
    C[pred,true,why]+=1
    if pred!=true: print(j,pred,m,Ls,m-Ls,x,why)
print(C)
