# the same in 50 digits, on few samples: every look where the theorem speaks
import mpmath as mp, random
mp.mp.dps=50; random.seed(3); said=bad=0; worst=mp.mpf(0)
def A(h,k,a,b):   # log integral, and its slopes by moments (recurrence in 50+ digits)
    m=h/k; s=1/mp.sqrt(k); al=(a-m)/s if a is not None else None; be=(b-m)/s if b is not None else None
    Q=lambda z:mp.erfc(z/mp.sqrt(2))/2
    if al is None and be is None: P=mp.mpf(1)
    elif al is None: P=Q(-be)
    elif be is None: P=Q(al)
    else: P=Q(al)-Q(be) if al>0 else Q(-be)-Q(-al)
    pa=mp.npdf(al)/P if al is not None else 0; pb=mp.npdf(be)/P if be is not None else 0
    M=[mp.mpf(1),pa-pb]
    for j in (2,3,4): M.append((j-1)*M[j-2]+(al**(j-1)*pa if al is not None else 0)-(be**(j-1)*pb if be is not None else 0))
    # y=m+s z
    y1=m+s*M[1]; y2=m*m+2*m*s*M[1]+s*s*M[2]; y3=m**3+3*m*m*s*M[1]+3*m*s*s*M[2]+s**3*M[3]; y4=m**4+4*m**3*s*M[1]+6*m*m*s*s*M[2]+4*m*s**3*M[3]+s**4*M[4]
    return mp.log(P)+h*h/(2*k)+mp.log(s*mp.sqrt(2*mp.pi)),(y1,-y2/2),(y2-y1**2,-(y3-y1*y2)/2,(y4-y2**2)/4)
for t in range(150):
    mp.mp.dps=120
    n=random.randint(2,6); y=[mp.mpf(random.gauss(0,2)) for _ in range(n)]
    L=[v-mp.mpf(10)**random.uniform(-3,1) if random.random()<.5 else None for v in y]; U=[v+mp.mpf(10)**random.uniform(-3,1) if random.random()<.5 else None for v in y]; N=[mp.mpf(10)**random.uniform(-2,1) for _ in y]
    h,k=mp.mpf(random.gauss(0,1)),mp.mpf(10)**random.uniform(-1,1)
    def F(h,k):
        f=g1=g2=a=b=c=mp.mpf(0)
        for yi,l,u,w in zip(y,L,U,N):
            q,(m1,m2),(v1,v2,v3)=A(h,k,l,u); f+=w*(q-h*yi+k*yi*yi/2); g1+=w*(m1-yi); g2+=w*(m2+yi*yi/2); a+=w*v1;b+=w*v2;c+=w*v3
        return f,g1,g2,a,b,c
    S=[]; q=F(h,k)
    for _ in range(60):
        f,g1,g2,a,b,c=q; D=a*c-b*b
        if D<=0: S=[];break
        sh,sk=-(c*g1-b*g2)/D,-(a*g2-b*g1)/D; lam=mp.sqrt(-(g1*sh+g2*sk)); S.append((f,lam)); r=mp.mpf(1)
        if lam<mp.mpf(10)**-40 or not mp.mpf(10)**-6<k<mp.mpf(10)**6: break
        while k+r*sk<=0: r/=2
        for _ in range(60):
            q=F(h+r*sh,k+r*sk)
            if q[0]<=f-r*lam**2/10: break
            r/=2
        h,k=h+r*sh,k+r*sk
    if not S or S[-1][1]>mp.mpf(10)**-20: continue
    best=S[-1][0]; Lam=1620/mp.sqrt(min(N))
    for f,lam in S[:-1]:
        u=lam*Lam
        if u<=.5:
            said+=1; b=(u+(1-u)*mp.log(1-u))/Lam**2; worst=max(worst,(f-best)/b); bad+=f-best>b*(1+mp.mpf(10)**-15)
print("in many digits: looks",said,"broken",bad,"largest share of the bound",mp.nstr(worst,12))
