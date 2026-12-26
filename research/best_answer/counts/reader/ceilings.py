"""Theorems 19 and 29 in the code: each ceiling over a box by itself, against
members inside it whose log-likelihood is worked out here in 60 digits from
the chances to pass a trial (or the masses). python ceilings.py nb|bg FIRST LAST"""
import sys, numpy as np, mpmath as mp
from collections import Counter
import surpyval.univariate.parametric._negative_binomial_windows as nb
import surpyval.univariate.parametric._beta_geometric_windows as bg
np.seterr(all="ignore"); mp.mp.dps=60; which=sys.argv[1]; inf=np.inf; C=Counter()
def data(rng):
    m=rng.integers(1,6); out=[]; big=rng.choice([4,12,60])
    while len(out)<m:
        lo=int(rng.choice([0,0,1,rng.integers(1,big)])); hi=rng.choice([inf,inf,lo+rng.integers(0,big)])
        top=hi if hi<inf else lo+big; s=int(rng.integers(lo,top+1)) if rng.random()<.6 else lo
        t=float(rng.choice([s,s,hi,rng.integers(s,top+1)]))
        if s==lo and t==hi: continue
        out.append((float(s),t,float(lo),float(hi),float(rng.choice([1,1,2,40,.5]))))
    return [np.array(v) for v in zip(*out)]
def tail_nb(e,a,q):  # sum over y>=e of w_e(y)
    r=a/q; return mp.hyp2f1(r+e,1,e+1,q)
def ll_nb(D,a,q):
    out=mp.mpf(0)
    for s,t,lo,hi,n in zip(*D):
        def S(e,d):
            if d==inf: return tail_nb(int(e),a,q)
            w=x=mp.mpf(1)
            for y in range(int(e),int(d)): w*=(a+q*y)/(y+1); x+=w
            return x
        l=mp.fsum(mp.log((a+q*j)/(j+1)) for j in range(int(lo),int(s)))
        out+=n*(l+mp.log(S(s,t))-mp.log(S(lo,hi)))
    return out
def ll_bg(D,a,b):
    out=mp.mpf(0); lr=lambda s,t: mp.fsum(mp.log((b+j)/(a+b+j)) for j in range(int(s),int(t)+1))
    for s,t,lo,hi,n in zip(*D):
        l=lr(lo,s-1)
        if t<inf: l+=mp.log(-mp.expm1(lr(s,t)))
        if hi<inf: l-=mp.log(-mp.expm1(lr(lo,hi)))
        out+=n*l
    return out
def side(rng,lowest,top):
    if rng.random()<.3: h=top-rng.exponential()*rng.choice([.5,4]) if rng.random()<.7 else top; return -inf,h
    h=top if rng.random()<.25 else top-rng.exponential()*3; return h-10**rng.uniform(-2.5,.8),h
for seed in range(int(sys.argv[2]),int(sys.argv[3])):
    rng=np.random.default_rng([seed,17]); D=data(rng)
    if which=="bg": R=bg._Rows(*D); squares=[bg._Square(R,k) for k in range(3)]
    else: R=nb._Rows(*D)
    for _ in range(6):
        if which=="bg":
            c=np.array([[*side(rng,0,0.),*side(rng,0,0.)]]); k=int(rng.integers(3)); T={"best of the box":squares[k].ceilings(c)[0][0]}
        else:
            u=side(rng,0,rng.choice([8.,2.,0.])); 
            if rng.random()<.1: u=(u[1],inf)
            c=np.array([[*u,*side(rng,0,0.)]]); T={}
            open_=np.isfinite(c[0,1]); last=c[0,3]<0
            T["rough"]=R.rough(c)[0]
            if open_ and (R.all_far or last): T["fine"]=R.fine(c)[0][0]
            if open_ and R.ended is not None: T["ended"]=R.ended.fine(c)[0][0]
            if open_ and R.early: T["corner"]=R.corner(c)[0]
        for _ in range(5):
            u0,u1,v0,v1=c[0]
            pick=lambda l,h: (l+rng.choice([0,1,rng.random()])*(h-l) if l>-inf and h<inf else h-rng.exponential()*rng.choice([.1,3,15]) if h<inf else l+rng.exponential()*3)
            u,v=mp.mpf(float(pick(u0,u1))),mp.mpf(float(pick(v0,v1)))
            if which=="bg":
                x,y=mp.exp(u),mp.exp(v); a,b={0:(x,y),1:(1/y,x/y),2:(x/y,1/y)}[k]; L=ll_bg(D,a,b)
            else:
                if v>=0 and not R.all_far: v=mp.mpf(-10)**-9
                if v>-1e-4 and not R.all_far and rng.random()<.5: v=mp.mpf(-1e-3) if v0<-1e-3 else v
                try: L=ll_nb(D,mp.exp(u),mp.exp(v))
                except Exception: C["no value"]+=1; continue
            for name,t in T.items():
                if not np.isfinite(t): C[name+" none"]+=1; continue
                gap=float(mp.mpf(float(t))-L); C[name]+=1; C[name+" within 1e-6"]+=gap<1e-6
                if gap<-1e-14*(1+abs(float(L)))-1e-15: C["BELOW "+name]+=1; print("BELOW",name,seed,gap,float(L),c,[list(v) for v in D],float(u),float(v)) if C["BELOW "+name]<3 else 0
print(which,dict(C))
