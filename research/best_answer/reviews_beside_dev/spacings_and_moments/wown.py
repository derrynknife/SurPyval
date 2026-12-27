"""WeibullAFT and WeibullPH by moments/spacings: maximum_check beside the equations worked out here in 50 digits, and with one number moved."""
import numpy as np,mpmath as mp,surpyval as sp,warnings,sys,collections,copy
src=open("own.py").read().split("r=np.random")[0]; sys.argv=["x","0"]+sys.argv[1:]; exec(src); from high import measure
C=collections.Counter(); W=collections.defaultdict(float); bad=[]; r=np.random.default_rng([271226,9])
for i in range(int(sys.argv[2])):
    nm=("WeibullAFT","WeibullPH")[i%2]; how=("MOM","MPS")[i//2%2]; k=int(r.integers(1,4)); n=int(r.choice([k+2,8,25])); Z=r.normal(size=(n,k)); kind=int(r.integers(7))
    x=np.exp(Z@r.normal(size=k)*.6+r.choice([.05,.5,2])*np.log(-np.log(r.uniform(size=n))))
    if kind==1: Z[:,0]=np.arange(n)%2; x=np.round(x,1)+.1
    if kind==2: x=x*10.**r.integers(-200,200)
    if kind==3: Z=Z*1e5+1e7
    if kind==4 and k>1: Z[:,1]=Z[:,0]*2
    if kind==5: Z=Z*1e-6
    cnt=r.integers(1,5,n) if r.uniform()<.4 else np.ones(n,int); cen=bool(r.uniform()<.5)
    try: m=getattr(sp,nm).fit(x,Z,n=cnt,how=how,center=cen)
    except Exception as e: C["refused",kind,type(e).__name__,str(e)[:60]]+=1; continue
    k0=m.maximum_check(); C[nm,how,k0.status]+=1
    fr=np.isfinite(m.phi_params); ZZ=Z[:,fr]; th,U,y,w=means(x,ZZ,cnt); a,b=[mp.mpf(float(v)) for v in m.dist_params]; ph=[mp.mpf(float(v)) for v in np.asarray(m.phi_params)[fr]]
    if nm=="WeibullPH": ph=[v/b for v in ph]
    c0=np.zeros(len(ph)) if m.center is None else np.asarray(m.center,float)[fr]
    # by the model: age over its fitted mean (moments) or over its middle
    e=max(abs(mp.exp(sum((U[j,p+1]-U[0,p+1])*(-ph[p]-th[p+1]) for p in range(len(ph))))-1) for j in range(n)); W[how,"slopes",kind]=max(W[how,"slopes",kind],float(e))
    z=[mp.exp(y[j]+sum(ph[p]*(U[j,p+1]-mp.mpf(float(c0[p]))) for p in range(len(ph)))) for j in range(n)]; T=sum(w)
    if how=="MOM":
        mu=sum(p*q for p,q in zip(w,z))/T; V=sum(p*(q/mu-1)**2 for p,q in zip(w,z))/T; e2=max(abs(a*mp.gamma(1+1/b)/mu-1),abs(mp.sqrt((mp.gamma(1+2/b)/mp.gamma(1+1/b)**2-1)/V)-1)); W[how,"moments",kind]=max(W[how,"moments",kind],float(e2)); off=float(max(e,e2))>1.1e-8
    else:
        o=sorted(range(n),key=lambda j:z[j]); zz=[];nn=[]
        for j in o:
            if zz and abs(mp.log(z[j]/zz[-1]))<mp.mpf(10)**-11: nn[-1]+=w[j]
            else: zz.append(z[j]); nn.append(w[j])
        def ms(l,b):
            t=mp.mpf(0);pv=(mp.mpf(0),mp.mpf(1))
            for v,q in zip(zz,nn):
                u=b*(mp.log(v)-l); H=mp.exp(u); F,S=-mp.expm1(-H),mp.exp(-H); t+=mp.log(F-pv[0] if F<.5 else pv[1]-S)+(q-1)*(u-H+mp.log(b/v)); pv=(F,S)
            return t+mp.log(pv[1])
        # Newton in (b, b*l), where it is concave
        f=lambda B,D: ms(D/B,B); B,D=b,b*mp.log(a); h=mp.mpf(10)**-12
        gB=(f(B+h,D)-f(B-h,D))/2/h; gD=(f(B,D+h)-f(B,D-h))/2/h; f0=f(B,D); HB=(f(B+h,D)+f(B-h,D)-2*f0)/h/h; HD=(f(B,D+h)+f(B,D-h)-2*f0)/h/h; X=(f(B+h,D+h)-f(B+h,D-h)-f(B-h,D+h)+f(B-h,D-h))/4/h/h; de=HB*HD-X*X
        gain=float(-(gB*gB*HD-2*gB*gD*X+gD*gD*HB)/de/2); W[how,"gain",kind]=max(W[how,"gain",kind],gain); off=gain>1.1e-6 or float(e)>1.1e-8
    if off and k0.status=="proven": bad.append((i,nm,how,kind,n,k,float(e),W[how,"gain",kind]))
    q=sp.from_dict(m.to_dict()); C["saved",q.maximum,q.maximum_exists,q.maximum_check().status]+=1
    for what in(0,1,2):
        for eps in(1e-3,1e-5,1e-7):
            t=copy.deepcopy(m)
            if what==2: v=np.array(t.phi_params,float); j=int(np.argmax(fr)); v[j]+=eps/np.ptp(Z[:,j]); t.phi_params=v
            else: v=np.array(t.dist_params,float); v[what]*=1+eps; t.dist_params=v
            t.params=np.concatenate([t.dist_params,t.phi_params])
            C["moved",how,what,eps,t.maximum_check().status]+=1
for a,b in sorted(C.items(),key=str): print(a,b)
for a,b in sorted(W.items(),key=str): print(a,"%.2g"%b)
print("bad",bad[:20],len(bad))
