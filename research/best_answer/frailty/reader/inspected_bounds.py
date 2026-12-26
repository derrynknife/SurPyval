# Theorem 19 and Lemma 5 of frailty.rst, each bound by itself, in 80 digits
import sys,time,mpmath as mp,numpy as np
mp.mp.dps=80; rng=np.random.default_rng([19,int(sys.argv[1])]); t0=time.time(); M=mp.mpf
def group():
    m=lambda k,s:[M(float(v)) for v in np.exp(rng.normal(size=k)*s-rng.choice([0,1,3]))]
    f=m(int(rng.integers(0,4)),1);r=m(int(rng.integers(0,4)),1);q=[tuple(sorted(m(2,1.5))) if rng.random()<.7 else (M(0),m(1,1)[0]) for _ in range(int(rng.integers(0,4)))]
    return f,r,q
def Lz(g,z): 
    f,r,q=g; o=M(1)
    for H in f: o*=z*H*mp.exp(-z*H)
    for H in r: o*=mp.exp(-z*H)
    for A,B in q: o*=mp.exp(-z*A)*-mp.expm1(-z*(B-A))
    return o
def ser(c): # product of truncated series
    o=[M(1),M(0),M(0),M(0),M(0)]
    for s in c: o=[mp.fsum(o[i]*s[k-i] for i in range(k+1)) for k in range(5)]
    return o
def poly(k): # derivatives in w of z^k e^-z as {power:coef}
    out=[{k:1}]
    for _ in range(4):
        d={}
        for p,a in out[-1].items(): d[p]=d.get(p,0)+a*p; d[p+1]=d.get(p+1,0)-a
        out.append(d)
    return out
top=lambda k:M(1) if k==0 else (M(k)/mp.e)**k
cw=lambda k:[mp.fsum(abs(a)*top(p) for p,a in d.items() if a) for d in poly(k)]
def Mof(g,law):
    f,r,q=g
    if law=="ln": c=[cw(1)]*len(f)+[cw(0)]*len(r)+[[M(1)]+[2*v for v in cw(0)[1:]]]*len(q)
    else: c=[[H**j*(mp.exp(-1)+j) for j in range(5)] for H in f]+[[H**j for j in range(5)] for H in r]+[[B**j if j else M(1) for j in range(5)] for A,B in q]
    return 24*ser([[v/mp.factorial(j) for j,v in enumerate(s)] for s in c])[4]
def logf(g,law,nu):
    return lambda w: mp.log(Lz(g,mp.exp(w)))+(nu*(w-mp.exp(w)) if law=="ga" else -nu*w*w/2 if law=="ln" else -w/2-nu*(mp.cosh(w)-1))
def norm(law,nu): return nu**nu/mp.gamma(nu) if law=="ga" else mp.sqrt(nu/2/mp.pi)
def peak(l):
    a,b=M(-60),M(8)
    for _ in range(170):
        c,d=a+(b-a)*M('.382'),a+(b-a)*M('.618')
        if l(c)<l(d): a=c
        else: b=d
    return (a+b)/2
def trap(l,w0,h,off=0):
    lt=l(w0); s=M(0)
    for sg in(1,-1):
        j=0 if sg==1 else 1
        while True:
            v=mp.exp(l(w0+(sg*j+off)*h)-lt); s+=v; j+=1
            if v<M(10)**-72 and j>3: break
    return s*h,lt
n=bad=0; tight=M(0); slope=0; e5=M(0); n5=0; ends=M(0)
while time.time()-t0<55:
    g=group(); f,r,q=g; m=len(f)+len(q)
    if m+len(r)==0: continue
    law=["ga","ig","ln"][rng.integers(3)]; th=M(float(np.exp(rng.uniform(-7,2.5)))); nu=1/th; l=logf(g,law,nu); w0=peak(l)
    K=m+nu if law=="ga" else m+nu+nu*max(-w0,0)+mp.sqrt(nu); h=min(M('.33')/mp.sqrt(K),M('.12'))
    I,lt=trap(l,w0,h/3); E=I*mp.exp(lt)*norm(law,nu)
    F=(lambda w:Lz(g,mp.exp(w))) if law=="ln" else (lambda u:Lz(g,u)); at=M(0) if law=="ln" else M(1); D=mp.taylor(F,at,3)
    m3,m4={"ga":(2*th**2,3*th**2+6*th**3),"ig":(3*th**2,3*th**2+15*th**3),"ln":(0,3*th**2)}[law]; mid=D[0]+th*D[2]+m3*D[3]; room=m4*Mof(g,law)/24
    n+=1; bad+=abs(E-mid)>room*(1+M(10)**-20); tight=max(tight,abs(E-mid)/room)
    # the slope at 0
    X=sum(f)+sum(r); Et=[];V=[]
    for A,B in q:
        Z=mp.exp(-A)-mp.exp(-B); a=((A+1)*mp.exp(-A)-(B+1)*mp.exp(-B))/Z; b=((A*A+2*A+2)*mp.exp(-A)-(B*B+2*B+2)*mp.exp(-B))/Z; Et.append(a);V.append(b-a*a)
    d=m-X-sum(Et); want=d*d-m+sum(V)+(d if law=="ln" else 0); slope=max(slope,abs(want-2*D[2]/D[0])/(1+abs(want)))
    if law!="ig":
        for off in(0,M('.37')): J,_=trap(l,w0,h,off); e5=max(e5,abs(J-I)/I/(3*mp.exp(-45))); n5+=1
        lt=l(w0)
        for sg in(1,-1):
            T=M('.01')
            while lt-l(w0+sg*T)<45: T*=M('1.05')
            s=M(0); j=0
            while True:
                v=mp.exp(l(w0+sg*(T+j*h))-lt); s+=v; j+=1
                if v<M(10)**-72: break
            ends=max(ends,s*h/I/(M('1.01')*mp.exp(-45)*(1+45*h/T)))
print(sys.argv[1],"Theorem 19: n",n,"outside",bad,"nearest",mp.nstr(tight,4),"slope off",mp.nstr(slope,3),"| Lemma 5: n",n5,"most of what is allowed",mp.nstr(e5,3),"ends",mp.nstr(ends,3))
