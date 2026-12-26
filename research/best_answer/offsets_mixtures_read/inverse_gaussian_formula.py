"""InverseGaussian and Gamma with an offset, complete data: against 40 digits."""
import sys,warnings,time
import numpy as np, mpmath as mp
import surpyval as sp
from surpyval.univariate.parametric.fitters.offset_formula import formula_peak, prove_formula
from surpyval.utils.no_maximum import NoFiniteMaximumError
warnings.simplefilter('ignore'); mp.mp.dps=45
seed,T,mode=int(sys.argv[1]),float(sys.argv[2]),sys.argv[3]
rng=np.random.default_rng(seed)
def sample():
    m=int(rng.choice([4,5,6,8,12,25])); t=rng.choice(['w','round','near','sym','left','dates','two','heavy'])
    x=rng.weibull(rng.choice([.6,1.2,2.,3.5,6.]),m)*10+3
    if t=='round': x=np.round(x)
    if t=='near':
        j=int(rng.integers(1,3)); o=np.argsort(x); x[o[1:1+j]]=x[o[0]]+10.**rng.uniform(-13,-3,j)
    if t=='sym':
        z=np.abs(rng.normal(size=m//2+1)); x=np.r_[z,-z,0]+10; x[0]+=10.**rng.uniform(-9,-1)*rng.choice([-1,1])
    if t=='left': x=30-x
    if t=='dates': x=np.round(x*1000)+1.7e9
    if t=='two': x=rng.choice([1.,2.,rng.uniform(2,50)],m)
    if t=='heavy': x=np.exp(rng.normal(0,3,m))
    n=np.ones(m if t!='sym' else len(x))
    if rng.random()<.3: n=rng.integers(1,8,len(x)).astype(float)
    if rng.random()<.1: n=rng.random(len(x))*10.**rng.uniform(-4,4)
    return t,x*rng.choice([1.,1.,1e-9,1e9]),n
def prof(x,n):
    X=[mp.mpf(float(v)) for v in x]; W=[mp.mpf(float(v)) for v in n]; N=mp.fsum(W); f=min(X)
    U=[v-f for v in X]
    def P(v):   # IG per unit; v gap
        w=[u+v for u in U]; M=mp.fsum(a*b for a,b in zip(w,W))/N
        r=mp.fsum(b/a for a,b in zip(w,W))/N-1/M
        L=mp.fsum(b*mp.log(a) for a,b in zip(w,W))/N
        return -mp.log(r)/2-1.5*L
    def LL(g,mu,lam):
        g,mu,lam=map(lambda q:mp.mpf(float(q)),(g,mu,lam)); s=0
        for a,b in zip(X,W):
            y=a-g; s+=b*(mp.log(lam/(2*mp.pi*y**3))/2-lam*(y-mu)**2/(2*mu**2*y))
        return s
    def sup(v): return N*(P(v)-(1+mp.log(2*mp.pi))/2)
    M=mp.fsum(a*b for a,b in zip(U,W))/N; V=mp.fsum(b*(a-M)**2 for a,b in zip(U,W))/N
    return P,LL,sup,-mp.log(V)/2,N,max(U),f
def scan(P,U):
    v=[U*mp.mpf(10)**(mp.mpf(k)/6) for k in range(-15*6,12*6)]
    p=[P(a) for a in v]; tops=[]
    d=[p[i+1]-p[i] for i in range(len(p)-1)]
    for i in range(1,len(p)-1):
        if p[i]>=p[i-1] and p[i]>p[i+1]:
            a,c=mp.log(v[i-1]),mp.log(v[i+1]); ph=(mp.sqrt(5)-1)/2
            for _ in range(70):
                q,r=c-ph*(c-a),a+ph*(c-a)
                if P(mp.exp(q))>P(mp.exp(r)): c=r
                else: a=q
            tops.append((P(mp.exp((a+c)/2)),mp.exp((a+c)/2)))
    return tops,max(p)
c={}; mx=0
def add(k): c[k]=c.get(k,0)+1
t0=time.time()
while time.time()-t0<T:
    t,x,n=sample()
    if np.ptp(x)==0: continue
    P,LL,sup,lim,N,U,f=prof(x,n); data=sp.SurpyvalData(x,w=n)
    share=float(sum(n[x==x.min()])/n.sum()); tops,scanmax=scan(P,U)
    found=formula_peak(sp.InverseGaussian,data); W=n/n.mean()
    add('formula %s'%(None if found is None else found.highest))
    tag=(t,x.tolist(),n.tolist())
    best=max([a for a,_ in tops],default=None)
    if found is not None:
        if found.highest and (best is None or best<=lim): print('SAID MAX, none',found,tops,lim,tag)
        if found.highest is False and max(scanmax,best or scanmax)>lim: print('SAID NONE, has',found,float(max(scanmax,best or scanmax)-lim),tag)
        if found.peaks!=len(tops): print('PEAKS',found.peaks,len(tops),tag)
    elif share<.33: add('open '+t)
    try: m=sp.InverseGaussian.fit(x,n=None,w=n,offset=True); w=m.maximum
    except NoFiniteMaximumError: w='refused'
    except Exception as e: w='other '+str(e)[:50]
    add('fit '+w)
    if w=='refused' and share<1/3 and max(scanmax,best or scanmax)>lim: print('REFUSED, has max',float(max(scanmax,best or scanmax)-lim),tag)
    if w=='verified':
        short=float((sup([v for a,v in tops if a==best][0])-LL(m.gamma,*m.params))*mp.mpf(len(n))/N) if best is not None else float('inf')
        mx=max(mx,short)
        if short>1.0e-6+1e-10: print('FALSE VERIFIED',short,m.gamma,m.params,float(f),m.maximum_gap,tag)
    if found is not None and found.highest:
        for _ in range(2):
            g=found.gamma-abs(rng.normal())*10.**rng.uniform(-6,0)*float(f-mp.mpf(found.gamma)); q=found.params*np.exp(rng.normal(size=2)*10.**rng.uniform(-6,0))
            o=prove_formula(sp.InverseGaussian,data,g,q)
            if o is None: add('pert none'); continue
            short=float((sup([v for a,v in tops if a==best][0])-LL(o[0],*o[1]))*mp.mpf(len(n))/N); mx=max(mx,short); add('pert ok')
            if short>1.0e-6+1e-10: print('FALSE prove_formula',short,o,tag)
print(seed,c,'max short',mx)
