"""LogNormalAFT and AFT(LogLogistic) by moments and spacings beside the page's formulas worked out here (mpmath, 50 digits)."""
import numpy as np,mpmath as mp,surpyval as sp,warnings,sys,collections; from high import measure; warnings.simplefilter("ignore"); mp.mp.dps=50
import copy
L={"LogNormal":sp.AFT(sp.LogNormal),"LogLogistic":sp.AFT(sp.LogLogistic)}; N=int(sys.argv[1]); C=collections.Counter(); W=collections.defaultdict(float); bad=[]
def logs(x,Z,n):
    U=mp.matrix([[1]+[mp.mpf(float(v)) for v in z] for z in Z]); y=mp.matrix([mp.log(mp.mpf(float(v))) for v in x]); k=U.cols; w=[int(v) for v in n]
    A=mp.matrix(k,k); b=mp.matrix(k,1)
    for i in range(U.rows):
        for p in range(k):
            b[p]+=w[i]*U[i,p]*y[i]
            for q in range(k): A[p,q]+=w[i]*U[i,p]*U[i,q]
    return mp.lu_solve(A,b),U,y,w
def means(x,Z,n):
    th,U,y,w=logs(x,Z,n); k=U.cols
    for _ in range(200):
        r=[mp.exp(y[i]-sum(U[i,p]*th[p] for p in range(k))) for i in range(U.rows)]; g=mp.matrix(k,1); A=mp.matrix(k,k)
        for i in range(U.rows):
            for p in range(k):
                g[p]+=w[i]*(r[i]-1)*U[i,p]
                for q in range(k): A[p,q]+=w[i]*r[i]*U[i,p]*U[i,q]
        d=mp.lu_solve(A,g); Q=lambda t:sum(w[i]*(mp.exp(y[i]-sum(U[i,p]*t[p] for p in range(k)))+sum(U[i,p]*t[p] for p in range(k))) for i in range(U.rows)); s=mp.mpf(1); q0=Q(th)
        while Q(th+s*d)>q0 and s>mp.mpf(10)**-30: s/=2
        th=th+s*d
        if max(abs(v) for v in d)<mp.mpf(10)**-35: break
    return th,U,y,w
r=np.random.default_rng([9960,1])
for i in range(N):
    law=("LogNormal","LogLogistic")[i%2]; how=("MOM","MPS")[i//2%2]; kind=i//4%9; k=[1,2,3,1,2,1,4,2,1][kind]; n=int(r.choice([k+2,k+3,8,20])); Z=r.normal(size=(n,k)); s=r.choice([.05,.5,2.])
    if kind==1: Z[:,0]=np.arange(n)%2
    if kind==3: Z=Z*1e-7
    if kind==4: Z=Z*1e6+3e7
    x=np.exp(1+np.clip((Z-Z.mean(0))/Z.std(0),-3,3)@r.normal(size=k)*.7+s*r.normal(size=n)); 
    if kind==5: x=x*10.**r.integers(-250,250)
    if kind==7: x=np.round(x,1)+.1
    if kind==8: x=np.exp(np.log(x)*8)
    cnt=r.integers(1,4,n) if i%5==0 else np.ones(n,int); center=bool(i%3)
    try: m=L[law].fit(x,Z,n=cnt,how=how,center=center)
    except Exception as e: C["refused"]+=1; bad.append((i,law,how,kind,n,k,type(e).__name__,str(e)[:160])); continue
    if law=="LogNormal" or how=="MPS": th,U,y,w=logs(x,Z,cnt)
    else: th,U,y,w=means(x,Z,cnt)
    res=[y[j]-sum(U[j,p]*th[p] for p in range(U.cols)) for j in range(n)]; T=sum(w)
    c0=np.asarray(m.center,float) if m.center is not None else np.zeros(k)
    shift=th[0]+sum(th[p+1]*mp.mpf(float(c0[p])) for p in range(k))
    if how=="MOM":
        if law=="LogNormal": P=[shift,mp.sqrt(sum(a*b*b for a,b in zip(w,res))/T)]
        else:
            V=sum(a*(mp.exp(b)-1)**2 for a,b in zip(w,res))/T; om=mp.findroot(lambda q:mp.tan(q)/q-1-V,(mp.mpf(10)**-20,mp.pi/2-mp.mpf(10)**-20),solver="bisect",maxsteps=400,tol=mp.mpf(10)**-35); P=[mp.exp(shift)*mp.sin(om)/om,mp.pi/om]
    true=[*( [] if how=="MPS" else P),*[-t for t in th[1:]]]
    pr=np.asarray(m.params,float); at0=pr[:2].copy()
    lab=(law,how,kind)
    got=[*([] if how=="MPS" else pr[:2]),*pr[2:]]
    scale=[1]*len(got)
    e=0
    for j,(g,t) in enumerate(zip(got,true)):
        if how=="MOM" and j==0 and law=="LogNormal": d=float(abs(mp.mpf(g)-t)/max(1,abs(t)))
        else: d=float(abs(mp.mpf(g)-t)/abs(t))
        e=max(e,d)
    W[lab]=max(W[lab],e); C["done"]+=1
    k0=m.maximum_check(); C[lab[:2]+(k0.status,m.maximum)]+=1; STAT=k0.status; q0=m.__class__.from_dict(m.to_dict()).maximum_check(); C["restored",q0.status]+=1
    for what in ("slope","a","b"):
        for eps in (1e-3,1e-5):
            t=copy.deepcopy(m)
            try:
                if what=="slope": j=0; w0=np.array(t.phi_params,float); w0[0]+=eps/max(np.ptp(Z[:,0]),1e-300); t.phi_params=w0
                else: w0=np.array(t.dist_params,float); w0[int(what=="b")]=w0[int(what=="b")]*(1+eps) if not(law=="LogNormal" and what=="a") else w0[0]+eps*w0[1]; t.dist_params=w0
                t.params=np.concatenate([t.dist_params,t.phi_params]); st=t.maximum_check(); C["moved",how,what,eps,st.status,"of",STAT]+=1
                if st.status=="proven" and how=="MOM": bad.append((i,lab,what,eps,"still proven",st.gap))
            except Exception as ex: C["moved error",repr(ex)[:90]]+=1
    if e>1e-7 and STAT=="proven": C["proven but off"]+=1
    if e>1e-7: bad.append((i,lab,n,"off by",e,[float(v) for v in got],[float(v) for v in true]))
    if how=="MPS":
        z=[mp.exp(v) for v in res]  # ages over the middle; the law moved back
        q=[float(mp.mpf(pr[0])-shift) if law=="LogNormal" else float(mp.mpf(pr[0])/mp.exp(shift)),pr[1]]
        o=sorted(range(n),key=lambda j:res[j]); zz=[]; nn=[]
        for j in o:
            if zz and abs(mp.log(z[j]/zz[-1]))<mp.mpf(10)**-12: nn[-1]+=w[j]
            else: zz.append(z[j]); nn.append(w[j])
        import high
        def ms(p):
            t=mp.mpf(0); pv=None
            for v,kk in zip(zz,nn):
                zv=(mp.log(v)-p[0])/p[1] if law=="LogNormal" else p[1]*mp.log(v/p[0]); J=1/(p[1]*v) if law=="LogNormal" else p[1]/v; F,S,ld=high.F(law,zv); t+=mp.log(F if pv is None else (F-pv[0] if F<.5 else pv[1]-S))+(kk-1)*(ld+mp.log(J)); pv=(F,S)
            return t+mp.log(pv[1])
        q=[mp.mpf(v) for v in q]; b0=ms(q); g=max(max(ms([q[0]+a*(q[1] if law=="LogNormal" else q[0]/q[1]),q[1]*(1+b)]) for a in (-1e-3,0,1e-3) for b in (-1e-3,0,1e-3) if (a,b)!=(0,0))-b0,0); W[lab+("mps gain near",)]=max(W[lab+("mps gain near",)],float(g))
        if g>1e-6 and STAT=="proven": C["PROVEN BUT LOWER"]+=1
        if g>1e-8: bad.append((i,lab,"spacings higher near by",float(g)))
[print(k,v) for k,v in sorted(C.items(),key=str)]; [print(k,"%.2g"%v) for k,v in sorted(W.items(),key=str)]; [print(*b) for b in bad[:25]]; print(len(bad))
