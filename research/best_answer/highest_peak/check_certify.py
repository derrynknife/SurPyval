"""Random members, in balls, against every bound of certify.py, and false claims put to it: python check_certify.py SEED SECONDS.
It can only show a fault, not prove."""
import sys, time, numpy as np
from collections import Counter
from certify import *
from samples import odd, ordinary, small
rng=np.random.default_rng(int(sys.argv[1])); seen=Counter(); faults=Counter(); closest={}; t0=time.time(); k=10**7+int(sys.argv[1])*10**5; F=lambda v:arb(float(v)); u=lambda:float(rng.random())
def held(tag,D,a,b,bound,note=()):
    """L(a, b) is not above the bound, for certain?"""
    if bound is None or not bound.is_finite(): return
    v=D.L(a,b); seen[tag]+=1; d=float(v-bound); closest[tag]=max(closest.get(tag,-INF),d)
    if v>bound:
        faults[tag]+=1
        if faults[tag]<4: print("FAULT",tag,k,name,float(a),float(b),d,note)
while time.time()-t0<float(sys.argv[2]):
    k+=1; name,data=(odd,small,small,ordinary)[k%4](k)
    if name not in("Normal","LogNormal"): continue
    s=Data(name,**data); s.source=(name,)+tuple(data[v] for v in("x","c","n","tl","tr"))
    if s.none or len(s.rows)>12: continue
    m=s.mirrored(); s.ownends=m.ownends=any(w[5] and (w[0]==w[2] or w[1]==w[3]) for w in s.rows); exact=any(w[5] for w in s.rows)
    lo,hi=max((w[0] for w in s.rows if w[0]>w[2]),default=-1),min((w[1] for w in s.rows if w[1]<w[3]),default=s.M); laws=[v for v,_,_ in normal.limits(problem(name,**data))]
    for _ in range(6):
        c=float(rng.choice([0,0,.5,1.])); a1=0. if u()<.3 and c==0 else 8*u()**2 if c==0 else 1+60*u(); a2=a1+np.exp(rng.uniform(-6,.5)); b1=rng.uniform(-10-a2*(1-c),6+a2*c); b2=b1+np.exp(rng.uniform(-5,.7)); U,down,_,_=plane(s,(a1,a2,b1,b2),c)
        for _ in range(3): a=F(a1)+(F(a2)-F(a1))*F(u()*.999+1e-3); be=F(b1)+(F(b2)-F(b1))*F(u()); held("P" if c==0 else "S",s,a,be-a*F(c),U,(a1,a2,b1,b2,c))
        if down: seen["P edge"]+=1; held("P edge",s,F(a2*(u()*.99+.01)),be,s.L(F(1e-30),be))
        for D in(s,m):
            h1=0. if u()<.4 else 10*u()**2; h2=h1+np.exp(rng.uniform(-6,1)); k1=0. if u()<.5 else .1*u()**3; k2=k1+np.exp(rng.uniform(-9,-1)); U,falls,corner,_=tilt(D,(h1,h2,k1,k2))
            for _ in range(3):
                h=F(h1)+(F(h2)-F(h1))*F(u()*.999+1e-3); q=F(k1)+(F(k2)-F(k1))*F(u()*.999+1e-3); a=q.sqrt(); b=h/a
                if not b>=Z: continue
                held("T",D,a,b,U,(h1,h2,k1,k2)); rows=[w for w in D.rows if w[2]>=0]
                if falls or corner: held("T edge" if falls else "T corner",D,a,b,sum((v*w[4] for (v,_),w in zip(D.edge(h if falls else F(1e-30),rows),rows)),zero))
            A,H=float(np.exp(rng.uniform(1,5))),float(np.exp(rng.uniform(2,7))); U=far_tail(D,A,H); h=H*(1+rng.exponential(1)*(u()<.8)); a=min(A,h/Z)*u()**2+1e-9; held("far tail",D,F(a),F(h)/F(a),U,(A,H))
        A=float(np.exp(rng.uniform(0,6))); j=int(rng.integers(0,s.M+1)); x=[s.t[j-1] if j else None,s.t[j] if j<s.M else None]; x=[x[0] if x[0] is not None else (None if u()<.5 else F(-2*u()-.1)),x[1] if x[1] is not None else (None if u()<.5 else F(1.1+2*u()))]
        for octave in(True,False):
            U=cell(s,A,j,*x,octave); g=F(rng.exponential(2)); at=x[1]-g if x[0] is None else x[0]+g if x[1] is None else x[0]+(x[1]-x[0])*F(u()); a=F(A)*F(1+u() if octave else np.exp(rng.exponential(1)*(u()<.8))); held("octave" if octave else "beyond",s,a,-a*at,U,(A,j))
    if lo==hi and not exact:
        t=Touch(s,lo)
        for x in(2.,3.,5.):
            a=F(x/float(t.d)); s1=F(t.mid+rng.normal()); s2=s1+F(.5*u()); aa=a*F(np.exp(rng.exponential(.3))); held("touch: over",s,aa,s1+(s2-s1)*F(u())-aa*s.t[lo],t.over(a,s1,s2)); r=t.reach(a)
            if r: held("touch: near",s,aa,r[0]+(r[1]-r[0])*F(u())-aa*s.t[lo],t.B); held("touch: near",s,aa,F(t.mid+rng.normal(0,.01))-aa*s.t[lo],t.B)
            held("touch: ends",s,aa,F(rng.uniform(-.5,.5))*aa*t.d-aa*s.t[lo],t.ends(a,None))
    if all((w[2]>=0 and w[3]<s.M) or not (w[5] or w[0]>=0 and w[1]<s.M) for w in s.rows):
        c1=s.balanced(); mc=-c1 if not isinstance(c1,int) else 0; f=Flat(s,c1); flat=sum((w[4]*((one if w[5] else s.t[w[1]]-s.t[w[0]])/(s.t[w[3]]-s.t[w[2]])).log() for w in f.closed),zero)+shares(f.u,f.v)
        for a0 in(.0625,.015625):
            if f.column(a0,64):
                for _ in range(5): held("flat column",s,F(a0*u()+1e-9),F(rng.uniform(-Z,Z)),flat)
            for D,g in((s,f),(m,Flat(m,mc))):
                if g.corner(a0): h=a0*u()+1e-9; a=h/Z*u()+1e-12; held("flat corner",D,F(a),F(h)/F(a),flat)
print({t:"%d, nearest %.1g"%(seen[t],closest.get(t,0)) for t in seen},"faults",dict(faults))
# false claims: a member that is not the best, a law that is not the limit, "none" where there is a best
C=Counter(); t0=time.time()
while time.time()-t0<float(sys.argv[2])/3:
    k+=1; name,data=(odd,small)[k%2](k)
    if name not in("Normal","LogNormal"): continue
    P=problem(name,**data)
    if P is None: continue
    word,v,at,i,why=normal.decide(P)
    if word=="highest" and not why.get("reached"):
        a,b=at; C["not the best: "+certify(name,**data,hint=(word,v,(a*1.02,b*1.02-.02),i,why),budget=3000)[0][:4]]+=1; C["said none: "+certify(name,**data,hint=("none",v,None,i,why),budget=3000)[0][:4]]+=1
    elif word=="none" and why["B"]<0: C["said highest: "+certify(name,**data,hint=("highest",v,(3.,-1.5),i,why),budget=3000)[0][:4]]+=1
print("false claims:",dict(C))
