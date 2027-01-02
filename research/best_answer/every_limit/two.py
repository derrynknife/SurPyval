from below import *
for j in (40,115):
    D=draw(14,j); print('draw',j,'exp of (l,s,e,r)');
    for d in D: print('   z',d[0][1],'came',float(d[1]),'range',float(d[2]),float(d[3]),'end',float(d[4]),'n',d[5])
    rng=np.random.default_rng(0)
    S=[(best(lambda t:steep_val(T,t),[rng.normal(0,2,2) for _ in range(6)]) if T else (0.,np.zeros(2)))+(T,kp) for T,kp in steep(D)]
    top=max(S,key=lambda a:a[0]); print(' steep limit',top[0],'gamma',-top[3], 'other limits',max([a[2] for a in limits(D,rng)],default=None))
    for B in (20,40,100,400,1000): print('   b',B,ll(top[1]+B*top[3]+np.r_[np.log(B),0],B,D))
    m,x=best(lambda t:ll(top[1]+np.r_[t[0],t[1]]+np.exp(t[2])*top[3]+np.r_[t[2],0],np.exp(t[2]),D),[np.r_[0.,0.,np.log(B)] for B in (5,20,60,200)])
    print(' climb from beside it',m,'b',np.exp(x[2]))
    m,x=best(lambda t:ll(t[:2],np.exp(np.clip(t[2],-25,7)),D),[np.r_[rng.normal(0,4,2),rng.normal(0,2)] for _ in range(80)]); print(' 80 plain starts',m,'b',np.exp(x[2]))
