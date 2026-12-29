"""CountsCeilingStages and CountsCeilingBeta(Best) in numbers beside _hypoexponential_maximum, _beta_geometric_maximum and _chord_ceiling: ceilings.py"""
import numpy as np, warnings; warnings.simplefilter('ignore'); from collections import Counter
from surpyval.univariate.parametric import _hypoexponential_maximum as H, _beta_geometric_maximum as B, _chord_ceiling as C
log,exp=np.log,np.exp; w=Counter(); cnt=Counter()
def far(name,a,b): w[name]=max(w[name],abs(a-b)/(1+abs(b))); cnt[name]+=1
def ceil(K,x0,x1,A,Bb):
    c=K*(x1-x0)**2; d=abs(Bb-A); return max(A,Bb) if .5*c<=d else .5*(A+Bb)+d*d/(2*c)+c/8
for q in range(300):
    r=np.random.default_rng([291229,7,q]); a,b=r.normal(-9,2,2); K=exp(r.normal(0,2)); x0=r.uniform(0,.5); x1=x0+r.uniform(0.01,.4); far('ceiling',ceil(K,x0,x1,a,b),float(C.over_ranges(np.array([a]),np.array([b]),np.array([x1-x0]),np.array([K]))[0]))
    # two stages
    N=int(r.integers(2,9)); lo=r.exponential(3,N)+.05; kind=r.integers(0,3,N); kind[0]=0; end=np.where(kind==0,lo,np.where(kind==1,np.inf,lo+r.exponential(2,N)+.05)); st=np.where((kind==2)&(r.uniform(size=N)<.3),0.,lo); n=r.integers(1,4,N).astype(float)
    R=H._Rows(st,end,n); c=r.uniform(.001,.97); u=exp(r.normal(-1,.7)); sw=lambda z:np.sinh(c*z)/c; S=lambda x:exp(-u*x)*(np.cosh(c*u*x)+sw(u*x)); f=lambda x:u*(1-c*c)*exp(-u*x)*sw(u*x)
    L=sum(n[i]*log(f(lo[i]) if kind[i]==0 else S(lo[i]) if kind[i]==1 else S(st[i])-S(end[i])) for i in range(N)); far('two stages, log-likelihood',L,float(R.at(np.array([c]),np.array([log(u)]))[0][0]))
    F=n[kind!=1].sum(); far('two stages, K',F*2*(1+c*c)/(1-c*c)**2,float(R.bend(np.array([0.]),np.array([c]))[0])/(1+1e-9))
    e=(1-c)/(1+c); rate=u*(1-c); one=sum(n[i]*(log(rate)-rate*lo[i] if kind[i]==0 else -rate*lo[i] if kind[i]==1 else log(exp(-rate*st[i])-exp(-rate*end[i]))) for i in range(N)); cnt['next to one fails']+=int(L>one-n.sum()*log(1-e)+1e-9)
    # BetaGeometric: rows (t,e,s,b)
    t=np.where(r.uniform(size=N)<.4,r.integers(0,4,N),0); s=t+r.integers(0,6,N); s[0]+=1; t[0]=0; kind=r.integers(0,3,N); kind[1]=0; bb=np.where(kind==0,s,s+r.integers(1,5,N)); fin=kind!=1; s=np.where(~fin&(s==t),s+1,s)
    if q%3==0:
        s=np.where(fin,0,np.maximum(s,1)); t=np.where(fin,0,t); t=np.minimum(t,s-(~fin)); s[0]=r.integers(1,5); t[0]=0; fin[0]=False
    R=B._Rows(t.astype(float),s.astype(float),np.where(fin,bb+1.,np.inf),n); th=exp(r.normal(-1,1.5)); pi=r.uniform(.03,.97); rho=lambda j,p=pi,q=th:(1-p+j*q)/(1+j*q); J=np.arange(0,30)
    P=lambda a,b:np.prod(rho(np.arange(a,b)))
    L=sum(n[i]*log(P(t[i],s[i])*((1-P(s[i],bb[i]+1)) if fin[i] else 1)) for i in range(N)); far('BetaGeometric, log-likelihood',L,float(R.at(np.array([th]),np.array([pi]))[0][0]))
    t0=r.uniform(0,.8); t1=t0+r.uniform(0,.2); lo_,hi=(float(v[0]) for v in R._chances_over(np.array([t0]),np.array([t1])))
    G=n[fin].sum(); U=sum(n[i]*np.sum(1/(1-hi+np.arange(t[i],s[i])*t1)) for i in range(N)); V=sum(n[i]*np.sum(1/(1-lo_+np.arange(t[i],bb[i] if fin[i] else s[i])*t0)) for i in range(N)) if lo_>0 else 0; cnt['limits of pi hold']+=int(G/hi<=U*(1+1e-12) and (lo_==0 or V<=G/lo_*(1+1e-12)))
    up=lambda j:(j/(1-hi+j*t0))**2; dn=lambda j:(j/(1+j*t1))**2
    K=sum(n[i]*((sum(up(j) for j in range(t[i],bb[i]))-sum(dn(j) for j in range(t[i],s[i]+1))) if fin[i] else sum(up(j)-dn(j) for j in range(t[i],s[i]))) for i in range(N)); far('K in theta',K+1e-9*abs(K),float(R.bend_in_theta(np.array([t0]),np.array([t1]))[0]))
    f0=r.uniform(.05,.8); f1=f0+r.uniform(0,.2); l,_=(float(v[0]) for v in R._chances_over(np.array([1/f1]),np.array([1/f0]))); up=lambda j:0 if j==0 else ((1-l)/((1-l)*f0+j))**2; dn=lambda j:0 if j==0 else 1/(f1+j)**2; fl=lambda j:0 if j==0 else 1/f0**2
    K=sum(n[i]*((sum(up(j) for j in range(t[i],bb[i]))-sum(dn(j) for j in range(t[i],s[i]+1))+fl(bb[i])) if fin[i] else sum(up(j)-dn(j) for j in range(t[i],s[i]))) for i in range(N)); far('K in phi',K+1e-9*abs(K),float(R.bend_in_phi(np.array([f0]),np.array([f1]))[0]))
    # near phi = 0
    level=-exp(r.normal(3,.7)); phi=R.least_phi(level); har=lambda a,b:sum(1/j for j in range(a,b+1)); late=[i for i in range(N) if fin[i] and s[i]>=1]
    if phi is not None:
        if late: top=sum(n[i]*log(phi*har(s[i],bb[i])) for i in late); cnt['near, late']+=1
        else:
            a=n[[i for i in range(N) if not fin[i] and t[i]==0 and s[i]>=1]].sum(); h=max(har(1,bb[i]) for i in range(N) if fin[i]); W=1+phi*h; v=min(1,W*a/(G+a)); top=a*log(v)+G*log(W-v); cnt['near, early']+=1
        cnt['near bound not under the level']+=int(not top<=level*(1-1e-12))
print({k:float(v) for k,v in w.items()}); print(dict(cnt))
