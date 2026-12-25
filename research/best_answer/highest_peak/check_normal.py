"""Random members against every bound of normal.py: python check_normal.py SEED SECONDS. It can only show a fault, not prove."""
import sys, time, numpy as np
from normal import *
from samples import odd, ordinary, small
rng=np.random.default_rng(int(sys.argv[1])); over={}; seen={}; faults=0; t0=time.time(); k=0
def held(tag,Q,a,b,bound,note=(),strict=False):
    """The highest of L(a, b) - bound; a doubtful one is worked out again in 80 digits."""
    global faults
    a,b,bound=(np.atleast_1d(v).astype(float) for v in np.broadcast_arrays(a,b,bound)); v=value(Q,a,b); seen[tag]=seen.get(tag,0)+len(a)
    with np.errstate(all="ignore"): d=np.where(np.isfinite(v)&(bound<inf),v-bound,-inf)
    for i in np.argsort(-d)[:3]:
        if d[i]>-1e-9: d[i]=L_mp(Q,a[i],b[i])-bound[i]
    i=int(np.argmax(d)); over[tag]=max(over.get(tag,-inf),d[i])
    if d[i]>1e-9 or strict and d[i]>1e-14*max(1,abs(bound[i])):
        faults+=1
        if faults<9: print("FAULT",tag,k,name,a[i],b[i],d[i],[np.ravel(x)[i] if np.size(x)>1 else x for x in note])
Z=6.; m=40
while time.time()-t0<float(sys.argv[2]):
    k+=1; name,data=(odd,ordinary,small)[k%3](k+10**6)
    if name not in("Normal","LogNormal"): continue
    P=problem(name,**data)
    if P is None: continue
    U=lambda:rng.random(m); B=limits(P)[0][0]
    # charts P and S, and the slope down from the flat laws
    for tag,c in(("P",0.),("S",rng.choice([.3,.5,1.]))):
        a1=np.where(U()<.3,0,rng.choice([.01,.3,2.,8.],m)*rng.uniform(.5,1.5,m)) if c==0 else rng.uniform(1,80,m); a2=a1+np.exp(rng.uniform(-6,.5 if c==0 else 2,m)); b1=rng.uniform(-10-a2*(1-c),6+a2*c); b2=b1+np.exp(rng.uniform(-5,.7,m)); u,_,hi,_=plane(P,(a1,a2,b1,b2),c)
        for _ in range(4): a=a1+(a2-a1)*U()+1e-9; held(tag,P,a,b1+(b2-b1)*U()-a*c,u,(a1,a2,b1,b2,c))
        if c==0:
            on=(a1==0)&(hi<0)
            if on.any(): a=a2*U(); b=b1+(b2-b1)*U(); held("P edge",P,a[on],b[on],value(P,0*b[on]+1e-13,b[on])+1e-11,(a2[on],b[on]))
    for Q in(P,P.mirrored()):
        h1=np.where(U()<.4,0,rng.choice([.1,1.,10.],m)*rng.uniform(.5,1.5,m)); h2=h1+np.exp(rng.uniform(-6,1.5,m)); k1=np.where(U()<.5,0,rng.choice([.001,.05],m)); k2=k1+np.exp(rng.uniform(-9,-1,m)); u,falls,corner,_=tilt(Q,Z,(h1,h2,k1,k2))
        for _ in range(4):
            h=h1+(h2-h1)*U()+1e-9; q=k1+(k2-k1)*U()+1e-12; a=np.sqrt(q); b=h/a; ok=b>=Z
            if ok.any(): held("T",Q,a[ok],b[ok],u[ok],(h1[ok],h2[ok],k1[ok],k2[ok]))
            for tag,on,e in(("T edge",falls&ok,h),("T corner",corner&ok,0*h+1e-12)):
                if on.any(): held(tag,Q,a[on],b[on],tilt_law(Q,e[on])[0],(h[on],q[on]))
        A=float(np.exp(rng.uniform(1,5))); H=float(np.exp(rng.uniform(2,8))); u=far_tail(Q,Z,A,H)
        if u<inf: h=H*np.exp(rng.exponential(1,m)*(U()<.8)); a=np.minimum(A,h/Z)*U()**rng.choice([.1,1,4]); held("far tail",Q,a,h/a,u,(A,H))
    # steep: an octave, and all beyond
    A=float(np.exp(rng.uniform(0,6))); o=np.unique(np.concatenate([[-3,-1,-.2,1.2,2,4],np.linspace(0,1,9),*[v[np.isfinite(v)] for v in(P.p,P.q)]])); i=rng.integers(0,len(o)+1,m); e=np.concatenate([[-inf],o,[inf]]); m1,m2=e[i],e[i+1]
    for tag,A2 in(("octave",2*A),("beyond",inf)):
        u=cells(P,A,m1,m2,A2)
        for _ in range(3):
            far=rng.exponential(2,m); at=np.where(np.isinf(m1),m2-far,np.where(np.isinf(m2),m1+far,m1+(np.where(np.isinf(m2),0,m2)-np.where(np.isinf(m1),0,m1))*U())); a=A*(1+U()) if A2<inf else A*np.exp(rng.exponential(1,m)*(U()<.8)); held(tag,P,a,-a*at,u,(A,m1,m2))
    # ranges that touch
    lo,hi=P.p[P.p>P.l].max(initial=-inf),P.q[P.q<P.r].min(initial=inf)
    if lo==hi and not P.ex.any():
        t=Touch(P,lo)
        for x in(2.,3.,5.):
            a=x/t.d; s1=t.s+rng.normal(0,1,m); s2=s1+rng.uniform(0,.5,m); u=t.over(a,s1,s2); aa=a*np.exp(rng.exponential(.3,m)); s=s1+(s2-s1)*U(); held("touch: over",P,aa,s-aa*t.c,u)
            near=t.reach(a)
            if near:
                s=near[0]+(near[1]-near[0])*U(); s=np.where(U()<.5,t.s+rng.normal(0,.01,m),s); held("touch: near",P,aa,s-aa*t.c,t.B,(near[0],near[1],s),True)
            s=rng.uniform(-aa*t.d/2,aa*t.d/2); held("touch: ends",P,aa,s-aa*t.c,np.maximum(t.ends(a,(t.s,t.s)),-inf),(a,))
    # the flat laws
    if any(x[1]=="flat" for x in limits(P)):
        f=Flat(P); flat=next(x[0] for x in limits(P) if x[1]=="flat")
        for a0 in(.2,.05,.01):
            if f.column(a0,Z): a=a0*U()**rng.choice([.3,1,3]); b=np.where(U()<.3,f.b+rng.normal(0,.1,m),rng.uniform(-Z,Z,m)); held("flat column",P,a,b,flat,(a0,),True)
            for Q in(P,P.mirrored()):
                if Flat(Q).corner(Z,a0): h=a0*U(); a=h/Z*U(); held("flat corner",Q,a,h/a,flat,(a0,),True)
    S,rest=counted(P)
    if S<inf: a=np.exp(rng.uniform(-3,6,m)); held("counted",P,a,-a*rng.uniform(-.2,1.2,m),S)
print(k,"samples; highest above its bound:",{t:"%.2g of %d"%(over[t],seen[t]) for t in over},"faults",faults)
