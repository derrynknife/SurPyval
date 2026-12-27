"""Theorem 21 of truncated_regressions.rst, 40 digits; no random numbers."""
import mpmath as mp
mp.mp.dps=40;f=mp.mpf
D=lambda n:[('L',0,5,10),('R',2,4,n),('X',0,3,1)]
L=lambda a,x,b:x-a if b==0 else (mp.exp(b*x)-mp.exp(b*a))/b
def val(d,b,h):
    s=f(0)
    for k,a,x,n in d:
        z=h*L(f(a),f(x),b);s+=n*(mp.log(-mp.expm1(-z)) if k=='L' else -z if k=='R' else mp.log(h)+b*x-z)
    return s
def P(d,b):
    "best over log h: concave; by golden halving of the slope"
    def sl(lh):
        h=mp.exp(lh);t=f(0)
        for k,a,x,n in d:
            z=h*L(f(a),f(x),b);t+=n*(z/mp.expm1(z) if k=='L' else -z if k=='R' else 1-z)
        return t
    lo,hi=f(-4000),f(60)
    for _ in range(150):
        m=(lo+hi)/2
        if sl(m)>0:lo=m
        else:hi=m
    return val(d,b,mp.exp(lo))
h=f(10)**-12
for n in(4,5):print('n',n,'P(0)',mp.nstr(P(D(n),0),6),"P'(0)",mp.nstr((P(D(n),h)-P(D(n),0))/h,5))
b=f(3);d=D(5);print('member',[mp.nstr(val([q],b,9*mp.exp(-15)),5) for q in d],mp.nstr(val(d,b,9*mp.exp(-15)),5))
lo,hi=f(4),f(5)
for _ in range(60):
    m=(lo+hi)/2
    if P(D(m),h)>P(D(m),0):lo=m
    else:hi=m
n=lo;print('n with slope 0',mp.nstr(n,8))
def groups(ds,bs):
    v=[mp.fsum(w*P(d,b) for w,d in ds) for b in bs];return [(mp.nstr(bs[i],4),mp.nstr(v[i],7)) for i in range(1,len(v)-1) if v[i]>=v[i-1] and v[i]>v[i+1]]
c,e=1000,f('.1');g=[((e/c)**j,[(k,a*c**j,x*c**j,q) for k,a,x,q in D(n)]) for j in range(3)]
print('three groups, peaks at',[x[0] for x in groups(g,[mp.exp(mp.mpf(i)/12) for i in range(-170,30)])])
two=[(1,[('L',0,f('.25'),100),('R',f('.1'),f('.2'),50),('X',0,f('.15'),10)]),(1,[('L',0,5,10),('R',2,4,5),('X',0,3,1)])]
print('two groups',groups(two,[mp.exp(mp.mpf(i)/60) for i in range(-60,260)]))
