"""weibull_direct_late.rst, Theorems 1 to 4 and the Lemmas. Seed 41270, fixed first; my own integrals, 90 digits."""
import numpy as np, mpmath as mp
mp.mp.dps=90;f=mp.mpf;r=np.random.default_rng(41270);inf=mp.inf
def J(l,u,b,p):
    "integral of t^p e^(bt)"
    if abs(b)<f(10)**-25: return (u**(p+1)-l**(p+1))/(p+1)
    def A(t):
        s=f(0);c=f(1)
        for i in range(p+1): s+=(-1)**i*c*t**(p-i)/b**(i+1);c*=p-i
        return s*mp.exp(b*t)
    return A(u)-(0 if l==-inf else A(l))
def mo(d,b):
    I=[mp.fsum(n*J(l,u,b,p) for l,u,n in d['w']) for p in range(4)];a=[x/I[0] for x in I];m=a[1]
    return m,a[2]-m*m,a[3]-3*m*a[2]+2*m**3,I[0]
def make(t):
    k=int(r.integers(2,8));kind=t%6;u=r.normal(0,1,k)*np.exp(r.normal(0,1));gap=np.exp(r.normal(0,1.5,k))
    if kind==0:gap[:]=np.inf
    if kind==1:gap[r.random(k)<.5]=np.inf
    if kind==3:gap=np.exp(r.uniform(-18,-6,k))      # a very short time under watch
    if kind==4:gap=np.exp(r.uniform(-9,1,k));gap[0]=np.inf
    n=r.integers(1,5,k).astype(object)
    if kind==5:gap[0]=np.inf;n[1:]=[int(10**r.uniform(1,7)) for _ in n[1:]]   # few from the start, very many late
    F=r.random(k)<.6;F[int(r.integers(0,k))]=True
    u=[f(float(x)) for x in u];c=mp.fsum(int(n[i])*u[i] for i in range(k) if F[i])/sum(int(n[i]) for i in range(k) if F[i]);u=[x-c for x in u]
    w=[(-inf if gap[i]==np.inf else u[i]-f(float(gap[i])),u[i],int(n[i])) for i in range(k)]
    n0=sum(q for l,_,q in w if l==-inf);M=max(u);al=min([l for l,_,_ in w if l!=-inf]+u);N=sum(q for _,_,q in w)
    return dict(w=w,n0=n0,M=M,al=al,R=M-al,N=N,kind=kind)
W=dict(L1=f(0),T2=f(0),T3=f(0),l=0,c=0,over=0);look={k:0 for k in range(6)};cnt={k:0 for k in range(6)};none=0;small=f(9);cond=0
for t in range(240):
    d=make(t);M,R,n0,N=d['M'],d['R'],d['n0'],d['N'];K=(lambda b:R+6/b) if n0 else (lambda b:R)
    F0=None if n0 else mo(d,f(0))[0]
    has=M>f(10)**-60 and (n0>0 or F0<0)
    # Lemma 1 at random shapes
    for _ in range(4):
        b=f(float(np.exp(r.normal(0,2.5))))/R
        if not n0 and r.random()<.4:b=-b
        a=mo(d,b);W['L1']=max(W['L1'],abs(a[2])/(a[1]*(R+(3/b if n0 else 0))))
    if not has: none+=1;continue
    cnt[d['kind']]+=1
    top=[l for l,u,q in d['w'] if u==M];nM=sum(q for l,u,q in d['w'] if u==M);a=max([f(0)]+[l for l in top if l!=-inf])
    g=lambda c:(c*M-1)*mp.exp(c*M)-(c*a-1)*mp.exp(c*a)-f(N)/nM
    lo,hi=f(0),1/M
    while g(hi)<0:hi*=2
    for _ in range(200):
        m=(lo+hi)/2
        if g(m)<0:lo=m
        else:hi=m
    c=hi;l=min(1/R,mp.sqrt(2*f(n0)/(mp.e*N))/M) if n0 else 4*abs(F0)/R**2
    W['l']+=not mo(d,l)[0]<=f(10)**-40;W['c']+=not mo(d,c)[0]>=-f(10)**-40
    lo,hi=l,c
    for _ in range(230):
        m=(lo+hi)/2
        if mo(d,m)[0]<0:lo=m
        else:hi=m
    bs=(lo+hi)/2
    if n0:small=min(small,bs*R)
    # Theorem 4 from three starts
    h=int(mp.ceil(mp.log(max(1,(R*c+6)/f('.214')*mp.log(c/l) if n0 else f('4.5')*R*(c-l)),2)))
    size=(lambda x,y:mp.log(y/x)) if n0 else (lambda x,y:y-x);mid=(lambda x,y:mp.sqrt(x*y)) if n0 else (lambda x,y:(x+y)/2)
    for b in(l,c,mid(l,c)):
        x,y=l,c;k=0;last=None;used=0;JJ=int(r.integers(0,11));pr=r.random()<.6
        while 1:
            k+=1;F,V,_,_=mo(d,b);q=K(b)*abs(F)/V
            if q<=f(1)/4:break
            s=size(x,y)
            if F<0:x=b
            else:y=b
            halved=size(x,y)<=s/2;val=abs(b*F) if n0 else abs(F)
            z=x+(y-x)*f(float(r.random()))**int(r.integers(1,9)) if pr else (b-F/V)
            second=(last is None or val<=last/2) and used<JJ
            if x<z<y and (halved or second):
                used+=not halved;last=val;b=z
            else:b=mid(x,y)
        look[d['kind']]=max(look[d['kind']],k);W['over']+=k>2*h+2+JJ
        for _ in range(4):
            W['T2']=max(W['T2'],abs(bs-b)*K(b)/-mp.log(1-q)) if q>f(10)**-40 else W['T2']
            nb=b-F/V;F,V,_,_=mo(d,nb);q2=K(nb)*abs(F)/V
            if q>f(10)**-15:W['T3']=max(W['T3'],q2/(f('.73')*q*q))
            b,q=nb,q2
print({k:(mp.nstr(v,6) if not isinstance(v,int) else v) for k,v in W.items()},'| with a best shape, by kind',cnt,'none',none,'| most looks',look,'| least b* R with some from the start',mp.nstr(small,4))
