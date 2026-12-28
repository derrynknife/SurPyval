"""Theorem 4 and the climb of logistic_direct, tried in 40 digits with this
script's own sums. Seeds fixed: 20261228, 2513, PART."""
import sys,time  # (mpmath is needed)
import numpy as np, mpmath as mp
mp.mp.dps=300; part,secs=int(sys.argv[1]),float(sys.argv[2]); rng=np.random.default_rng([20261228,2513,part])
psi=lambda z: mp.log1p(mp.exp(-z)); F=lambda z:1/(1+mp.exp(-z)); m=mp.mpf
def G(rows,th,d=False):
    k=len(th); v=m(0); g=[m(0)]*k; H=mp.zeros(k); b=th[0]
    def add(n,r,d1,d2):
        for i in range(k):
            g[i]+=n*d1*r[i]
            for j in range(k): H[i,j]+=n*d2*r[i]*r[j]
    for c,n,r,tau in rows:
        z=mp.fsum(p*q for p,q in zip(r,th)); f=F(z)
        if c==0: v+=n*(psi(z)+psi(-z)-mp.log(b)); add(n,r,2*f-1,2*f*(1-f)); g[0]-=n/b; H[0,0]+=n/b**2
        if c==1: v+=n*psi(-z); add(n,r,f,f*(1-f))
        if c==-1: v+=n*psi(z); add(n,r,f-1,f*(1-f))
        if c==2:
            D=b*tau; r2=[r[0]+tau]+r[1:]; z2=z+D; f2=F(z2)
            v+=n*(-mp.log(f2-f))                                  # the chance itself, not Lemma 1's terms
            add(n,r,f,f*(1-f)); add(n,r2,f2-1,f2*(1-f2)); g[0]-=n*tau/mp.expm1(D); H[0,0]+=n*tau**2/(4*mp.sinh(D/2)**2)
    return v,mp.matrix(g),H
def climb(rows,th,pos,stop=False):
    big=0
    for it in range(3000):
        if max(abs(q) for q in th)>250 and stop: return th,v,it
        v,g,H=G(rows,th); h=mp.lu_solve(H,-g); lam2=-(g.T*h)[0]
        if lam2<m(10)**-50: return th,v,it
        s=m(1)
        if pos and th[0]+h[0]<=0: s=-m("0.9")*th[0]/h[0]
        while True:
            to=[p+s*q for p,q in zip(th,h)]
            if (not pos or to[0]>0) and G(rows,to)[0]<=v-s*lam2/10: break
            s/=2
            if s<m(10)**-60: return None,v,it
        th=to
    return None,v,400
from scipy.optimize import linprog
def agrees(rows,pos):
    # Theorem 2: is there a direction that agrees with every row
    A=[];E=[]; k=len(rows[0][2])
    for c,_,r,t in rows:
        r=np.array([float(q) for q in r])
        if c==0: E.append(r)
        if c==1: A.append(r)
        if c==-1: A.append(-r)
        if c==2: r2=r.copy(); r2[0]+=float(t); A+= [r,-r2]
    best=0
    for i in range(k):
        for sg in(1,-1):
            o=np.zeros(k); o[i]=-sg; q=linprog(o,A_ub=np.array(A) if A else None,b_ub=np.zeros(len(A)) if A else None,A_eq=np.array(E) if E else None,b_eq=np.zeros(len(E)) if E else None,bounds=[(0 if pos else -1,1)]+[(-1e3,1e3)]*(k-1),method="highs")
            if q.status==0: best=max(best,-q.fun)
    return best>1e-7
def ended(rows,th):
    v,g,H=G(rows,th); I=H**-1; lam=mp.sqrt((g.T*I*g)[0]); R=[r for _,_,r,_ in rows]+[[r[0]+t]+r[1:] for c,_,r,t in rows if c==2]
    if th[0]<=0 or any(abs(mp.im(q))>0 for q in [lam]): return None
    kap=max(mp.sqrt((mp.matrix(r).T*I*mp.matrix(r))[0]) for r in R); return lam*max(kap,(2+max([th[0]*t for c,_,_,t in rows if c==2],default=m(0)))*mp.sqrt(I[0,0])/th[0])<=m("0.5")
none_ok=0
end=time.time()+secs; tried=0; worst=m(0); steps=0; noans=0; kinds={}; mb=0
while time.time()<end:
    p=int(rng.integers(0,3)); N=int(rng.integers(3+p,14)); only=rng.random()<.3
    rows=[]
    for _ in range(N):
        c=int(rng.choice([1,-1] if only else [0,0,1,-1,2,2])); y=float(rng.normal(0,rng.choice([1,3])))
        if only: c=-1 if rng.random()<1/(1+np.exp(-y)) else 1
        rows.append((c,int(rng.integers(1,5)),[m(y),m(1)]+[m(float(q)) for q in rng.normal(size=p)],m(float(10**rng.uniform(-4,1.3)))))
    pos=any(c in(0,2) for c,*_ in rows)
    sep=agrees(rows,pos)
    try: th,v,it=climb(rows,[m(1)]+[m(0)]*(p+1),pos,sep)
    except ZeroDivisionError:
        assert sep; noans+=1; continue
    if sep:
        assert th is None or ended(rows,th) in(False,None),("an answer though a direction agrees",th)
        if th is not None and th[0]>0 : none_ok+=1
        noans+=1; continue
    if th is None: print("no end",it,rows); continue
    if not pos and th[0]<=0: mb+=1; continue
    assert ended(rows,th); steps=max(steps,it)
    # other starts end there too
    s2=[m(float(10**rng.uniform(-2,1)))]+[m(float(q)) for q in rng.normal(0,2,p+1)]; t2,v2,i2=climb(rows,s2,pos)
    if t2 is None: print("not ended",rows,s2,i2,flush=True); continue
    assert max(abs(a-b) for a,b in zip(th,t2))<m(10)**-15*(1+max(abs(a) for a in th)),("another end",th,t2)
    steps=max(steps,i2)
    H0=G(rows,th)[2]; L=mp.cholesky(H0**-1)
    for _ in range(6):
        e=mp.matrix([m(float(q)) for q in rng.normal(size=p+2)]); e=e/mp.norm(e)*m(float(10**rng.uniform(-4,.3))); at=[a+b for a,b in zip(th,L*e)]
        if at[0]<=0: continue
        va,g,H=G(rows,at); I=H**-1; lam=mp.sqrt((g.T*I*g)[0]); R=[r for _,_,r,_ in rows]+[[r[0]+t]+r[1:] for c,_,r,t in rows if c==2]
        kap=max(mp.sqrt((mp.matrix(r).T*I*mp.matrix(r))[0]) for r in R); sb=mp.sqrt(I[0,0])/at[0]; D0=max([at[0]*t for c,_,_,t in rows if c==2],default=m(0)); M=max(kap,(2+D0)*sb); u=lam*M
        if u>m("0.5") or u==0: continue
        tried+=1; bound=(u+(1-u)*mp.log(1-u))/u**2*lam**2; dist=mp.sqrt((mp.matrix([a-b for a,b in zip(th,at)]).T*H*mp.matrix([a-b for a,b in zip(th,at)]))[0]); tstar=-mp.log(1-u)/M
        worst=max(worst,(va-v)/bound,dist/tstar); kinds["only looked at" if not pos else "others"]=kinds.get("only looked at" if not pos else "others",0)+1
        assert (va-v)<=bound*(1+m(10)**-20) and dist<=tstar*(1+m(10)**-20),("BROKEN",u)
print("places",tried,kinds,"nearest to a bound",mp.nstr(worst,8),"most steps",steps,"no best answer",noans,"of them ran off and never passed Theorem 4",none_ok,"best with b<=0",mb)
