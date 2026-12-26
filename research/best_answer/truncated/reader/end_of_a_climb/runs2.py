"""The wrong side: c (so one failure's age) moved until the true slope is a
little below 0, then neighbours tried; the code's answer beside the truth."""
import numpy as np
from runs import *
def make(h,m,lr,wr,l0,w0,c0):
    need=w0+2*wr/m; wh=1/(1/need+c0/need*h)
    s=np.r_[np.full(m,l0+w0),np.full(m,wh),lr+wr,lr+wr]; l=np.r_[np.full(m,l0),np.zeros(m),lr,lr]
    q=s.max(); s,l=s/q,l/q
    z0=np.r_[np.zeros(m),np.full(m,h),1.,-1.]; z=(z0-z0.mean())/z0.std(); f=np.r_[np.ones(2*m,bool),False,False]
    return Seen(s,np.where(f,s,INF),l,np.full(s.size,INF),np.c_[np.ones(s.size),z],np.ones(s.size),1e-10,0.),f,(s*q,l*q,z0)
def best(S):
    a=W._flat_probit(S)
    return a if a is None or a[1] is None else (a[0],getattr(a[1],'k',a[1]))
def look(S,f):
    a=best(S)
    if a is None or a[1] is None: return None
    g,cl=W._slope(S,"probit",a[1]); on=(S.X@a[1]>0)&~f; t,e=true(S,on,a[1])
    ok=cl and np.array_equal((np.array(e)>0)[~f],on[~f]) and on[~f].all()
    return (t,g) if ok else None
if __name__=="__main__":
    bad=0; tried=0
    for seed in range(60):
        r=np.random.default_rng([seed,74]); h=10.**-r.uniform(5.8,6.4); m=int(r.integers(1,4)); a=(r.integers(0,5)/10,r.integers(1,5)/10,r.integers(0,4)/10,r.integers(1,3)/10)
        cs=np.linspace(0,.9,10); v=[look(*make(h,m,*a,c)[:2]) for c in cs]
        j=[i for i in range(9) if v[i] and v[i+1] and v[i][0]*v[i+1][0]<0]
        if not j: continue
        lo,hi=cs[j[0]],cs[j[0]+1]; sl=v[j[0]][0]
        for _ in range(14):
            c=(lo+hi)/2; w=look(*make(h,m,*a,c)[:2])
            if w is None: break
            if w[0]*sl>0: lo=c
            else: hi=c
        for c in c+np.linspace(-1e-4,1e-4,21):
            S,f,D=make(h,m,*a,c); w=look(S,f)
            if w is None: continue
            tried+=1
            if w[0]<0<w[1]-1e-6:
                bad+=1; way=W._flat(S,"probit")
                if bad<=8: print("seed",seed,"c %.8f h %.3g true %.3g got %.3g rises %s"%(c,h,*w,way.rises), D if bad==1 else "")
    print("tried",tried,"said to rise by more than 1e-6 where it falls:",bad)
