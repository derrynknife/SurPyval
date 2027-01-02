import sys; from lim import *
seed=int(sys.argv[1]); N=int(sys.argv[2]); EX=int(sys.argv[3]); from collections import Counter; C=Counter()
for j in range(N):
    rng=np.random.default_rng([seed,j]); p=2; kind=rng.integers(3)
    D=[]
    for i in range(rng.integers(4,8)):
        z=float(rng.integers(0,3)); g=sorted(rng.choice(np.arange(1,9),4,replace=False)/4.)
        l=g[0] if (kind==0 or rng.random()<.4) else -inf
        r=g[3] if rng.random()<.5 else inf
        t=rng.integers(EX,4)
        if t==0: s=e=g[1]
        elif t==1: s,e=g[1],r
        elif t==2: s,e=l,g[2]
        else: s,e=g[1],g[2]
        D.append((np.array([1.,z]),l,s,e,r,float(rng.integers(1,4))))
    if len({d[0][1] for d in D})<2: C['rank']+=1; continue
    ru=rule(D)
    if ru and any(d[2]==d[3] for d in D): C['rule, exact']+=1; continue
    L=limits(D,rng)
    if ru:
        for T,kp in steep(D):
            o=best(lambda t:steep_val(T,t),[rng.normal(0,2,2) for _ in range(5)]) if T else (0.,np.zeros(2))
            B=40.; v=ll(o[1]+B*kp+np.r_[np.log(B),0],B,D); C['steep reached' if v>o[0]-1e-2 else 'STEEP NOT']+=1
            L.append(('steep',np.array([len(T)]),o[0],o[1]))
        C['rule, no exact']+=1
    Ls=max([a[2] for a in L],default=-inf)
    # members, in coordinates that let every limit be reached: start from many scales
    st=[]
    for _ in range(14):
        b=np.exp(rng.normal(0,1.5)); st.append(np.r_[rng.normal(0,3,2)-np.r_[b,0],np.log(b)])
    # and starts beside each limit
    for a in sorted(L,key=lambda a:-a[2])[:3]:
        pass
    m,x=best(lambda t:ll(t[:2],np.exp(np.clip(t[2],-25,6)),D),st)
    B=np.exp(x[2]); far=x[2]<-8 or B>200 or (abs(x[0]+1.25*B)>25+3*B) or abs(x[1])>25+3*B
    # is each limit reached along its own way?
    for a in L:
        if a[0]=='steep': m=max(m,m); continue
        kp=KAP[tuple(a[1]),a[0]=='flat']
        if not np.isfinite(a[2]): C['inf limit']+=1; print('LIMIT INF',seed,j,a); continue
        v=-inf
        for T in (20,60,200):
            if a[0]=='rare': q=ll(a[3][:2]+T*kp/max(1e-9,min([abs(d[0]@kp) for d,q in zip(D,a[1]) if q])),np.exp(np.clip(a[3][2],-30,30)),D)
            else: q=ll(a[3]+T*kp,np.exp(-T),D)
            v=max(v,q if np.isfinite(q) else -inf)
        C['reached' if v>a[2]-1e-2 else 'NOT REACHED']+=1
        if v<a[2]-1e-2: print('notreached',seed,j,a,v,kp)
        m=max(m,min(v,m if v>Ls else v))
    tag='nolim' if Ls==-inf else ('above' if m>Ls+1e-7 else ('near' if m>Ls-1e-3 else 'BELOW'))
    C[tag,'rule' if ru else '','far' if far else 'in']+=1
    if (tag in('above','nolim') and far) or (tag=='BELOW' and not ru) :
        print(seed,j,tag,far,m,Ls,x,[ (a[0],a[1].tolist(),round(a[2],6)) for a in L if a[2]>Ls-1e-6][:2],flush=True)
print(C)
