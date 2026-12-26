"""Members of the curve of Theorem 26a, in 40 digits: the chance of [e, m] in [e, d] is the share, for a curve of a."""
import sys; sys.path.insert(0,sys.argv[1])
import mpmath as mp,random; mp.mp.dps=40; random.seed(20461233)
def p(a,b,e,m,d):
    f,S,T=mp.mpf(1),mp.mpf(0),mp.mpf(0)
    for y in range(e,d+1):
        S+=f; T+=f if y<=m else 0; f*=(b+y)/(a+b+y+1)
    return T/S
bad=n=0; none=0
for _ in range(60):
    e=random.choice([0,0,1,3,20]); d=e+random.randint(1,25); m=random.randint(e,d-1); v=mp.mpf(m-e+1)/(d-e+1)
    for a in (mp.mpf(10)**random.uniform(-3,3),): 
        q=[p(a,mp.mpf(10)**k,e,m,d) for k in range(-6,9)]; none+=not all(x>v for x in q) or not all(x>y for x,y in zip(q,q[1:]))
    phi=v+(1-v)*mp.mpf(random.choice([1e-3,.1,.5,.9]))
    for a in (100,300,1000,5000):
        a=mp.mpf(a)*(d+1); lo,hi=mp.mpf(10)**-12,mp.mpf(10)**9*a
        if not p(a,lo,e,m,d)>phi>p(a,hi,e,m,d): bad+=1; continue
        for _ in range(130):
            c=mp.sqrt(lo*hi); lo,hi=(c,hi) if p(a,c,e,m,d)>phi else (lo,c)
        n+=abs(p(a,lo,e,m,d)-phi)<1e-25
print("members with just that share",n,"not found",bad,"p not falling in b, or not above v:",none)
