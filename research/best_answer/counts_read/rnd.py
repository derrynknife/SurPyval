import sys,time,importlib,numpy as np,mpmath as mp
np.seterr(all='ignore'); mp.mp.dps=50
fam=sys.argv[1]; m=importlib.import_module('surpyval.univariate.parametric.'+{'NB':'_negative_binomial_maximum','BG':'_beta_geometric_maximum','H':'_hypoexponential_maximum'}[fam])
rng=np.random.default_rng([31415,len(fam),ord(fam[0])]); T=time.time(); N=0; w=[0]; bad=[]; fin=0; sl=[0]
while time.time()-T<25:
    N+=1; kind=rng.integers(0,3); size=3
    if fam=='H':
        x=np.exp(rng.uniform(-12,12))*np.exp(rng.normal(0,rng.choice([.01,1,4]),3)); wd=x*10.**rng.uniform(-9,3,3)
        st=np.array([x[0],x[1],[x[2],-np.inf][rng.integers(0,2)]]); en=np.array([x[0],np.inf,x[2]+wd[2]]); n=np.ones(3)
        R=m._Rows(st,en,n); c=float(rng.choice([0,1-10**rng.uniform(-10,0),10**rng.uniform(-9,0)])); s=float(R.first+rng.normal(0,2)); v,g,h,o=R.at(np.array([c]),np.array([s]))
        C=mp.mpf(c); mu=mp.exp(mp.mpf(s))
        def S(x): z=mu*mp.mpf(float(x)); return mp.exp(-z)*(mp.cosh(C*z)+(mp.sinh(C*z)/C if c else z))
        z=mu*mp.mpf(float(st[0])); f=mu*(1-C**2)*mp.exp(-z)*(mp.sinh(C*z)/C if c else z)
        ex=mp.log(f)+mp.log(S(st[1]))+mp.log((S(st[2]) if st[2]>0 else 1)-S(en[2])); wh=(c,s,st,en)
    elif fam=='NB':
        y=int(np.exp(rng.uniform(0,6))); a=int(np.exp(rng.uniform(0,6.5))); b=a+1+int(np.exp(rng.uniform(0,5))); r0=int(np.exp(rng.uniform(0,6.5)))
        R=m._Rows(np.array([y,a,r0],float),np.array([y,b,np.inf]),np.ones(3)); th=float(rng.choice([0,10**rng.uniform(-14,0),10**rng.uniform(0,6)])); s=float(rng.uniform(-5,12)); t=np.array([th]); S=np.array([s])
        v,g,h,o=R.at(R._table(t),t,S); M=mp.exp(mp.mpf(s)); H=mp.mpf(th)
        lp=-mp.log1p(M*H); f=mp.exp(lp/H) if th else mp.exp(-M); q=[f]; 
        for k in range(max(y,b,r0)): f=f*(1+k*H)/(k+1)*M/(1+M*H); q.append(f)
        tail=1-mp.fsum(q[:r0]); 
        ex=mp.log(q[y])+mp.log(mp.fsum(q[a:b+1]))+mp.log(tail) if tail>mp.mpf(10)**-30 else None; wh=(th,s,y,a,b,r0)
    else:
        t0=int(rng.integers(0,4)); e=t0+int(np.exp(rng.uniform(0,6)))-1; l=e+1+int(np.exp(rng.uniform(0,5))); q=1+int(np.exp(rng.uniform(0,6)))
        R=m._Rows(np.array([t0,0,0.]),np.array([e,q,q-1.]),np.array([l,np.inf,q]),np.ones(3)); th=float(rng.choice([0,10**rng.uniform(-14,0),10**rng.uniform(0,9)])); pi=float(rng.choice([10**rng.uniform(-12,0),1-10**rng.uniform(-9,0)])); v,g,h,o=R.at(np.array([th]),np.array([pi]))
        P,H=mp.mpf(pi),mp.mpf(th); rho=lambda j:(1-P+j*H)/(1+j*H); lr=[mp.log(rho(j)) for j in range(max(l,q)+1)]
        ex=mp.fsum(lr[t0:e])+mp.log(-mp.expm1(mp.fsum(lr[e:l])))+mp.fsum(lr[:q])+mp.fsum(lr[:q-1])+mp.log(P/(1+(q-1)*H)); wh=(th,pi,t0,e,l,q)
    if ex is None or not np.isfinite(o[0]): continue
    fin+=1; d=abs(float(mp.mpf(float(v[0]))-ex)); w.append(d/o[0])
    if d>o[0]: bad.append((d,o[0],wh))
print(fam,'cases',N,'finite',fin,'largest error/allowance',max(w),'beyond',len(bad),'finite',sum(np.isfinite(q[0]) for q in bad)); [print('  ',b) for b in sorted([q for q in bad if np.isfinite(q[0])],key=lambda q:-q[0]/abs(q[1]))[:9]]
