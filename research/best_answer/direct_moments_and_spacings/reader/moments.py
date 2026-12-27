from mpmath import *
mp.dps=60
G=lambda t:loggamma(1+2*t)-2*loggamma(1+t)
G1=lambda t:2*psi(0,1+2*t)-2*psi(0,1+t)
w=[mpf(0)]*6; al=[mpf(0)]*6; least=1; up=True
for i in range(-80,31):
    ts=mpf(10)**(mpf(i)/20) ; c=G(ts); t=max(sqrt(6*c)/pi,c/(2*log(2))); least=min(least,t/ts)
    for k in range(6):
        e=1-t/ts; up&=e>=-mpf(10)**-45; w[k]=max(w[k],e); al[k]=max(al[k],abs(gamma(1+ts)/gamma(1+t)-1)) if ts<=20 else al[k]
        g=G(t); t=t+2*sqrt(g)*(sqrt(c)-sqrt(g))/G1(t)
print("t",[nstr(x,4) for x in w],"alpha, t up to 20",[nstr(x,3) for x in al],"start",nstr(least,4),up)
P=lambda s:1-sqrt(s)*cot(sqrt(s)); P1=lambda s:(sqrt(s)/sin(sqrt(s))**2-cot(sqrt(s)))/(2*sqrt(s))
w=[mpf(0)]*5; up=True
for i in range(1,400):
    ss=pi**2/4*(1-mpf(10)**(-mpf(i)/20) if i<200 else mpf(10)**(-mpf(i-200)/20)); p=P(ss); s=min(3*p,pi**2/4)
    for k in range(5):
        d=s/ss-1; up&=d>=-mpf(10)**-45; w[k]=max(w[k],d); s-=(P(s)-p)/P1(s)
print("s",[nstr(x,4) for x in w],up)
# Lemma 5 with an infinite end, finite differences, three laws
mp.dps=30
laws=dict(normal=(lambda w:-w*w/2,lambda w:-w,lambda w:mpf(-1)),logistic=(lambda w:w-2*log1p(exp(w)),lambda w:1-2/(1+exp(-w)),lambda w:-2*exp(w)/(1+exp(w))**2),gumbel=(lambda w:w-exp(w),lambda w:1-exp(w),lambda w:-exp(w)),lev=(lambda w:-w-exp(-w),lambda w:-1+exp(-w),lambda w:-exp(-w)))
for n,(h,h1,h2) in laws.items():
    q=mpf('.7'); lo=mpf(-60) if n!='lev' else mpf(-4.4)
    cdf=lambda x:quad(lambda v:exp(h(v)),[lo,-10,-3,x]) if lo<-10 else quad(lambda v:exp(h(v)),[lo,-3,-2,x])
    d=mpf('1e-6'); g=[log(cdf(q+j*d)) for j in(-1,0,1)]; direct=(g[0]-2*g[1]+g[2])/d**2
    I=cdf(q); D=exp(h(q))/I
    f=lambda w:(lambda th:exp(h(w))/I*((D-h1(w)*th)**2-h2(w)*th**2))(D*cdf(w)/exp(h(w)))
    mp.dps=15; v=-quad(f,[max(lo,-14)+mpf('1e-9'),-3,0,q],maxdegree=5); mp.dps=30
    print(n,nstr(direct,8),nstr(v,8))
