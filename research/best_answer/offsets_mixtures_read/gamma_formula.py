import sys
SEED,T0=int(sys.argv[1]),float(sys.argv[2])
sys.argv=['x',str(SEED),'0','x']
exec(open(__import__('os').path.join(__import__('os').path.dirname(__file__),'inverse_gaussian_formula.py')).read().split("c={}; mx=0")[0])
mp.mp.dps=60
def signs(x,n):
    X=[mp.mpf(float(v)) for v in x]; W=[mp.mpf(float(v)) for v in n]; N=mp.fsum(W); f=min(X); U=max(X)-f
    out=[];vs=[]
    for k in range(-14*8,9*8):
        v=U*mp.mpf(10)**(-mp.mpf(k)/8); w=[a-f+v for a in X]   # coming in: k rising
        A=mp.fsum(a*b for a,b in zip(w,W))/N; H=1/(mp.fsum(b/a for a,b in zip(w,W))/N)
        D=mp.log(A)-mp.fsum(b*mp.log(a) for a,b in zip(w,W))/N; t=1-H/A
        out.append(D>-mp.log(t)-mp.digamma(1/t)); vs.append(v)
    return out,vs
# reorder: from far to near
c={}
def add(k): c[k]=c.get(k,0)+1
import itertools; t0=time.time(); worst=0
while time.time()-t0<T0:
    t,x,n=sample()
    if np.ptp(x)==0: continue
    d=sp.SurpyvalData(x,w=n); fo=formula_peak(sp.Gamma,d); s,vs=signs(x,n)
    order=sorted(range(len(vs)),key=lambda i:-vs[i]); s=[s[i] for i in order]
    pk=sum(1 for a,b in zip(s,s[1:]) if a and not b)
    add('None '+t if fo is None else 'peaks %d'%fo.peaks)
    if fo is None: continue
    if fo.peaks!=pk: print('PEAKS',fo.peaks,pk,fo.gamma,t,x.tolist(),n.tolist())
    if n.sum()>0 and fo.rises_from_the_limit!=s[0]: print('START',fo,t,x.tolist(),n.tolist())
    if not s[-1] and fo.peaks==0: print('END',t)
    if rng.random()<.25 and len(set(x))>3:
        m=sp.Gamma.fit(x,w=n,offset=True); add('fit '+m.maximum)
        if fo.peaks:
            now=float(sp.Gamma._neg_ll_func(m.surv_data,*m.params,m.gamma,0.,1.)); at=float(sp.Gamma._neg_ll_func(m.surv_data,*fo.params,fo.gamma,0.,1.)); worst=max(worst,now-at)
            if now-at>1e-6*max(1,abs(at)*1e-6): print('SHORT',now-at,m.gamma,fo.gamma,m.maximum,x.tolist(),n.tolist())
print(SEED,c,worst)
