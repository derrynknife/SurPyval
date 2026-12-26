import sys,time,warnings,collections,numpy as np,mpmath as mp,surpyval as sp
from scipy.optimize import minimize
from scipy.special import gammaln
from surpyval.univariate.parametric import _negative_binomial_windows as W
warnings.simplefilter('ignore'); np.seterr(all='ignore'); C=collections.Counter(); T=time.time(); s0=int(sys.argv[1]); s=s0; slow=0; ex=[]
def own(P,first,last,low,high,n,Y=6000):   # own likelihood from log masses, sums to Y (and a check that the rest is nothing)
    r,q=P; j=np.arange(Y+1); lf=gammaln(r+j)-gammaln(r)-gammaln(j+1)+r*np.log1p(-q)+j*np.log(q); m=np.exp(lf); cs=np.r_[0,np.cumsum(m)]; rest=max(1-cs[-1],0)
    def ch(a,b): return cs[np.minimum(b,Y).astype(int)+1]-cs[a.astype(int)]+np.where(np.isinf(b),rest,0)
    t=np.sum(n*(np.log(ch(first,last))-np.log(ch(low,high)))); return t if np.isfinite(t) else -1e300
while time.time()-T<55:
    rng=np.random.default_rng([1212,s]); s+=1; N=int(rng.choice([4,6,10,25])); r=np.exp(rng.uniform(-3,4)); m=np.exp(rng.uniform(-1,4)); y=rng.negative_binomial(r,r/(r+m),N)
    mode=int(rng.integers(0,3)); low=np.minimum(rng.integers(0,8,N),y) if mode!=1 else np.zeros(N,int); high=(y+rng.integers(0,12,N)).astype(float) if mode else np.full(N,np.inf)
    if rng.random()<.3: high=np.where(rng.random(N)<.5,high,np.inf)
    c=rng.choice([[0],[0,0,1],[0,1,-1]][int(rng.integers(0,3))],N); c=np.where(np.isfinite(high)&(y==high)&(c==1),0,c); n=rng.integers(1,5,N)
    # k = y + 1; running at k means y >= k
    x=np.where(c==1,y,y+1).astype(float); x=np.where((c==1)&(y==0),0,x); tr=np.where(np.isfinite(high),high+1,np.inf)
    try: d=sp.SurpyvalData(x,c,n,tl=low.astype(float),tr=tr); R=W.windowed(d); S=W._sets(d)
    except Exception as e: C['data '+type(e).__name__+str(e)[:40]]+=1; continue
    if R is None: C['not covered or gathers']+=1; continue
    first,last,lo,hi,nn=S; f=lambda v:-own((np.exp(np.clip(v[0],-40,25)),1/(1+np.exp(-np.clip(v[1],-300,14)))),first,last,lo,hi,nn)
    G=[(f((a,b)),a,b) for a in np.linspace(-7,9,17) for b in np.linspace(-8,8,17)]+[(f((a,np.log(max(mm,1e-3))-a)),a,np.log(mm)-a) for a in (3,6,9,12) for mm in (.3,1,3,10,30)]; G.sort(); best=(np.inf,None)
    for g in G[:4]:
        q=minimize(f,g[1:],method='Nelder-Mead',options=dict(xatol=1e-9,fatol=1e-12,maxiter=900)); 
        if q.fun<best[0]: best=(q.fun,q.x)
    top=-best[0]; v=best[1]; r,q=np.exp(np.clip(v[0],-40,25)),1/(1+np.exp(-np.clip(v[1],-300,14))); u=np.array([np.log(r*q)]); w=np.array([np.log(q)])
    mine=R.at(u,w)[0][0]
    if abs(mine-top)>1e-7*(1+abs(top)): C['likelihoods differ']+=1; ex.append(('DIFF',s-1,mine,top,r,q)); continue
    E=W.edges(R); B=max(e.log_likelihood for e in E); interior=top>B+1e-6
    t=time.time(); g=W.shortfall(d,(r,1-q)); slow=max(slow,time.time()-t); C['interior' if interior else 'at an edge','proven' if g is not None else 'no proof']+=1
    if interior and g is None: ex.append(('NOPROOF',s-1,N,r,1-q,'above the edges by',top-B))
    if not interior and top>B+1e-9*(1+abs(B)) : C['barely above']+=1
    if g is not None:
        for short in (1e-5,1e-3,1e-1):
            z=rng.normal(size=2); a,b=0,1e-7
            while top+f(v+b*z)<short and b<1e3: b*=2
            for _ in range(45): k=(a+b)/2; a,b=(k,b) if top+f(v+k*z)<short else (a,k)
            p=v+b*z; got=top+f(p); C['off']+=1
            if .9*short<got<9*short and W.shortfall(d,(np.exp(p[0]),1-1/(1+np.exp(-p[1])))) is not None: ex.append(('*** FALSE',s-1,got)); C['FALSE']+=1
    # the edges' best laws against a finer search along each edge
    if s%4==0:
        for e in E:
            if e.kind=='poisson': val=R.at(np.linspace(-14,9.2,4000),np.full(4000,-200.))[0].max()
            elif e.kind=='log-series': val=R.at(np.full(4000,-200.),-np.exp(np.linspace(-14,3.5,4000)))[0].max()
            else: continue
            if val>e.log_likelihood+1e-7: ex.append(('*** edge law missed',s-1,e.kind,val-e.log_likelihood)); C['edge missed']+=1
print(s0,s-s0,dict(C),'slowest proof %.2f s'%slow); [print('  ',e) for e in ex[:7]]
