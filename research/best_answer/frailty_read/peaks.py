"""Exponential with a gamma frailty: groups (failures D, time at risk T); profile over theta, level free."""
import mpmath as mp
mp.mp.dps=60
def prof(K,R,B,eps,ths):
    g=[]
    for j in range(1,K+1):
        a=mp.mpf(eps)*mp.mpf(R)**j; T=1/a; t=mp.sqrt(B*a)
        g+=[(mp.nint(T*mp.exp(s*t)),T) for s in(1,-1)]
    out=[];l=mp.mpf(0)
    for th in ths:
        nu=1/th
        for _ in range(60):   # Newton in the level, concave
            r=mp.exp(l); d1=sum(D-(D+nu)*r*T/(nu+r*T) for D,T in g); d2=-sum((D+nu)*nu*r*T/(nu+r*T)**2 for D,T in g); st=-d1/d2; l+=st
            if abs(st)<mp.mpf(10)**-40: break
        r=mp.exp(l); out.append(sum(D*l+D*mp.log(T)+mp.loggamma(D+nu)-mp.loggamma(nu)-mp.loggamma(D+1)+nu*mp.log(nu)-(D+nu)*mp.log(nu+r*T) for D,T in g))
    return g,out
K,R,B,eps=3,10**5,14,mp.mpf(10)**-18
e=[mp.mpf(k)/4 for k in range(0,84)]; ths=[eps*mp.mpf(10)**x for x in e]
g,p=prof(K,R,B,eps,ths); print([(mp.nstr(a,8),mp.nstr(b,8)) for a,b in g])
for i in range(1,len(p)-1):
    if (p[i]-p[i-1])*(p[i+1]-p[i])<0: print('peak' if p[i]>p[i-1] else 'dip','theta',mp.nstr(ths[i],4),mp.nstr(p[i],10))
