"""Theorem 7d (b): at D = 0 the log-likelihood less B beside omega^2 C / 2, in 40 digits"""
from mpmath import mp,mpf as M,exp,log,findroot
mp.dps=40
def lik(law,a,b,rows):
    S=lambda y:(1/(1+exp(a*y+b)) if law=='logistic' else -mp.expm1(-exp(-(a*y+b))))
    f=lambda y:a*exp(-(a*y+b))*(1/(1+exp(-(a*y+b)))**2 if law=='logistic' else exp(-exp(-(a*y+b))))
    return sum(n*(log(f(p) if c==0 else S(p))-log(S(l))) for l,p,c,n in rows)
for law in('logistic','largest'):
    for name,mk in (('one entry',lambda t:[(0,M('.3'),0,1),(0,M('.9'),0,1),(0,M('1.6'),0,1),(0,t,0,1)]),('entries apart',lambda t:[(0,M('.2'),0,1),(M('.5'),M('.9'),0,2),(M('.4'),M('2.5'),1,1),(M('.7'),t,0,1)])):
        def D(t):
            R=mk(t);d=sum(n for l,p,c,n in R if c==0);H=d/sum(n*(p-l) for l,p,c,n in R); return sum(n*(exp(-H*l)-exp(-H*p)) for l,p,c,n in R)-sum(n*exp(-H*p) for l,p,c,n in R if c==0)
        t=None
        for i in range(12,200):
            u,v=M(i)/10,M(i+1)/10
            if D(u)*D(v)<0: t=findroot(D,(u,v),solver='anderson',tol=1e-60); break
        if t is None: print(law,name,'no zero'); continue
        R=mk(t); d=sum(n for l,p,c,n in R if c==0);H=d/sum(n*(p-l) for l,p,c,n in R);B=d*log(H)-d
        P=sum(n*(p*exp(-H*p)-l*exp(-H*l)) for l,p,c,n in R)+sum(n*p*exp(-H*p) for l,p,c,n in R if c==0); E=sum(n*exp(-2*H*p) for l,p,c,n in R if c==0); r=sum(n*(exp(-2*H*l)-exp(-2*H*p)) for l,p,c,n in R)
        S=E-r if law=='logistic' else -(E+r)/3; C=H**2/d*P**2+S
        for w in (M('1e-3'),M('1e-6')):
            x=w*H*P/d; b=-log(w if law=='logistic' else 2*w); print(law,name,'last age',mp.nstr(t,6),'C',mp.nstr(C,8),'| 2 (l - B)/omega^2',mp.nstr(2*(lik(law,H*(1+x),b,R)-B)/w**2,8))
