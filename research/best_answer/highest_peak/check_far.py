"""Random points in the steep region, the strip and the tails, against the ceiling of their cell. Points that seem to be above it
in floating point, and the two nearest to it, are worked out in 80 digits. Usage: python check_far.py 0 (or 1)"""
import sys; sys.path.insert(0,sys.path[0])
import numpy as np,time
from collections import Counter
from ceiling import *; from samples import *
C=Counter(); W={}; t0=time.time(); k=int(sys.argv[1])-2; rng=np.random.default_rng(int(sys.argv[1]))
def note(name,v,bound,info,Q=None,pts=None):
    j=np.argsort(-(np.where(np.isfinite(v),v,-inf)-bound))[:2]; v=np.where(v>bound+1e-7,-inf,v)  # (those above are settled in 80 digits)
    v[j]=[L_mp(Q,pts[0][i],pts[1][i]) for i in j]
    g=v-bound; W[name]=max(W.get(name,-inf),float(np.max(np.where(np.isfinite(g),g,-inf)))); C[name]+=np.size(v)
    j=int(np.argmax(np.where(np.isfinite(g),g,-inf)))
    if np.isfinite(g).any() and np.nanmax(np.where(np.isfinite(g),g,-inf))>1e-6: print("ABOVE",name,k,info(j),float(g.flat[j]))
while time.time()-t0<70:
    k+=2; name,data=(odd if k%2 or True else ordinary)(k) if k%4<2 else ordinary(k); P=problem(name,**data)
    if P is None: continue
    for A in (4.,64.):
        A2=A*np.exp(rng.exponential(1.5,400)); m=rng.uniform(-.3,1.3,400); note("steep",P.L(A2,-A2*m),np.full(400,steep(P,A,50).max()),lambda j:(A,A2[j],m[j]),P,(A2,-A2*m))
    for A in (2.,16.):
        e=np.concatenate([[-1e6],np.linspace(0,1,41),[1e6]]); u=sweep(P,A,2*A,e[:-1],e[1:]); a=A*np.exp(rng.uniform(0,np.log(2),400)); m=rng.uniform(-.5,1.5,400)
        note("sweep",P.L(a,-a*m),u[np.clip(np.searchsorted(e,m)-1,0,len(u)-1)],lambda j:(A,a[j],m[j]),P,(a,-a*m))
    for Z,a0 in ((4.,.01),(6.,.1),(9.,1e-5),(15.,.01)):
        cells=60; u=strip(P,Z,a0,cells); e=np.linspace(-Z-a0,Z,cells+1); a=a0*np.exp(-rng.exponential(2,600)); b=rng.uniform(-Z-a0,Z,600); note("strip",P.L(a,b),u[np.clip(np.searchsorted(e,b)-1,0,cells-1)],lambda j:(Z,a0,a[j],b[j]),P,(a,b))
        for Q,nm in ((P,"up"),(P.mirrored(),"down")):
            u,e=tail(Q,Z,64.,64.,60); z0=Z*np.exp(rng.exponential(1.,800)) if P.law!="smallest" and P.law!="largest" else Z+rng.exponential(3.,800); h=64*np.exp(rng.uniform(np.log(1e-6),np.log(10),800)); a=h/np.abs(Q.F.rho(z0)); ok=(a<=64.); a,z0,h=a[ok],z0[ok],h[ok]
            note(nm,Q.L(a,z0),u[np.clip(np.searchsorted(e,h)-1,0,len(u)-1)],lambda j:(Z,a[j],z0[j],h[j]),Q,(a,z0))
print(dict(C)); print("highest above its ceiling:",{a:"%.2g"%b for a,b in W.items()})
