# E's theorem, by a quadrature of my own: number of local maxima of the best log-likelihood over theta, three frailties
import mpmath as mp,sys
mp.mp.dps=50
fam=sys.argv[1]; K=int(sys.argv[2]); R=mp.mpf(sys.argv[3]); B=mp.mpf(sys.argv[4]); e=mp.mpf(sys.argv[5])
gr=[]
for j in range(1,K+1):
    a=R**j; t=mp.sqrt(B*a); T=1/(e*a)
    for s in(1,-1): gr.append((mp.nint(T*mp.exp(s*t*mp.sqrt(e))),T))
assert min(d for d,_ in gr)>=1
def prior(w,th): return -w*w/2/th if fam=="lognormal" else ((w-mp.expm1(w))/th if fam=="gamma" else -w/2-(mp.cosh(w)-1)/th)
def lap(l,th):
    # the integral over w relative to scale by the trapezoid rule on +-14 widths round its peak
    tot=mp.mpf(0)
    for D,T in gr:
        f=lambda w:D*(w+l)-T*mp.exp(w+l)+prior(w,th)-(D*mp.log(D/T)-D)
        g=lambda w:D-T*mp.exp(w+l)+mp.diff(lambda q:prior(q,th),w)
        w=mp.mpf(0)
        for _ in range(60):
            dd=-T*mp.exp(w+l)-(mp.exp(w)/th if fam=="gamma" else (1/th if fam=="lognormal" else mp.cosh(w)/th)); sl=D-T*mp.exp(w+l)+({"lognormal":-w/th,"gamma":-mp.expm1(w)/th,"inverse_gaussian":-mp.mpf(1)/2-mp.sinh(w)/th}[fam]); st=-sl/dd; w+=st
            if abs(st)<mp.mpf(10)**-35: break
        sd=1/mp.sqrt(-dd); top=f(w); h=sd/4
        z=mp.fsum(mp.exp(f(w+h*i)-top) for i in range(-60,61))*h
        n=mp.sqrt(2*mp.pi*th) if fam!="gamma" else mp.sqrt(2*mp.pi*th)*mp.exp(mp.loggamma(1/th)-(1/th-mp.mpf(1)/2)*mp.log(1/th)+1/th-mp.log(2*mp.pi)/2)
        tot+=top+mp.log(z/n)
    return tot
def P(th):
    l=mp.mpf(0); sq=mp.sqrt(e); best=None
    lo,hi=-3*sq*R**(mp.mpf(1)/2),3*sq*R**(mp.mpf(1)/2)
    # concave in l: parabola steps
    w=mp.sqrt(e+th)/10
    for _ in range(8):
        a,b,c=lap(l-w,th),lap(l,th),lap(l+w,th); d=(a-2*b+c)
        mv=w*(a-c)/(2*d); l+=mv; w/=4
        if abs(mv)<w*1e-3: break
    return lap(l,th)
grid=[e*R*mp.mpf(10)**(mp.mpf(i)*mp.log10(R)*K/ (10*K)-1) for i in range(0,10*K+6)]
v=[P(t) for t in grid]; pk=[mp.nstr(grid[i],4) for i in range(1,len(v)-1) if v[i]>v[i-1] and v[i]>v[i+1]]
print(fam,"K",K,"interior peaks of the best log-likelihood on the grid:",len(pk),pk)
