import mpmath as mp
mp.mp.dps=60
def P(a,b,c):
    Q=mp.matrix([[-a,a,0],[0,-b,b],[c,0,-c]]); return mp.expm(Q)
def l(x): p=P(*[mp.exp(v) for v in x]); return sum(mp.log(p[i,i]) for i in range(3))
for j in (1,2,3,4):
    s=4*mp.pi*j/mp.sqrt(3)-2*mp.pi/(3*mp.sqrt(3)); x=[mp.log(s)]*3; h=mp.mpf(10)**-12
    e=lambda v:[a+h*b for a,b in zip(x,v)]
    d1=lambda v:(l(e(v))-l(e([-q for q in v])))/(2*h); d2=lambda v:(l(e(v))-2*l(x)+l(e([-q for q in v])))/h**2
    print(j,mp.nstr(s,6),"slopes",[mp.nstr(d1(v),2) for v in([1,0,0],[0,1,0])],"along",mp.nstr(d2([1,1,1])/3,6),"across",mp.nstr(d2([1,-1,0])/2,6),mp.nstr(d2([1,1,-2])/6,6))
