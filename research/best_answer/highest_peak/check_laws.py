"""Random members, in balls, against every bound of certify_laws.py, and false claims put to it: python check_laws.py SEED SECONDS.
It can only show a fault, not prove."""
import sys, time, numpy as np
from collections import Counter
from certify_laws import *
from samples import odd, ordinary, small
rng=np.random.default_rng(int(sys.argv[1])); seen=Counter(); faults=Counter(); closest={}; t0=time.time(); k=10**7+int(sys.argv[1])*10**5; F=lambda v:arb(float(v)); u=lambda:float(rng.random())
def held(tag,L,bound,note=()):
    """L is not above the bound, for certain?"""
    if bound is None or not bound.is_finite() or not L.is_finite(): return
    seen[tag]+=1; d=float(L-bound); closest[tag]=max(closest.get(tag,-INF),d)
    if L>bound:
        faults[tag]+=1
        if faults[tag]<4: print("FAULT",tag,k,name,d,[float(v) if isinstance(v,(arb,float)) else v for v in note])
def between(x,y): return F(x)+(F(y)-F(x))*F(u()*.998+1e-3)
while time.time()-t0<float(sys.argv[2]):
    k+=1; name,data=(odd,small,small,ordinary)[k%4](k)
    if name not in LAWS: continue
    s=Data(name,**data)
    if s.none or len(s.rows)>12: continue
    P=problem(name,**data); m=s.mirrored(); args=(name,)+tuple(data[v] for v in("x","c","n","tl","tr"))
    if s.lev: s,m,P=m,s,P.mirrored()
    s.other,m.other=m,s; W=s.law; s.ownends=m.ownends=any(w[5] and (w[0]==w[2] or w[1]==w[3]) for w in s.rows); exact=any(w[5] for w in s.rows); law=W.name+" "
    lo,hi=max((w[0] for w in s.rows if w[0]>w[2]),default=-1),min((w[1] for w in s.rows if w[1]<w[3]),default=s.M)
    for _ in range(6):
        c=float(rng.choice([0,0,.5,1.])); a1=0. if u()<.3 and c==0 else 8*u()**2 if c==0 else 1+40*u(); a2=a1+np.exp(rng.uniform(-6,.5)); b1=rng.uniform(-5-a2*(1-c),4+a2*c); b2=b1+np.exp(rng.uniform(-5,.7)); U,down,_=plane(s,(a1,a2,b1,b2),c,True)
        for _ in range(3): a=between(a1,a2); be=between(b1,b2); held(law+("P" if c==0 else "S"),s.L(a,be-a*F(c)),U,(a1,a2,b1,b2,c))
        if down: a,be=F(a2*(u()*.99+.01)),between(b1,b2); held(law+"P edge",s.L(a,be),s.L(F(1e-30),be),(a,be))
        for D in(s,m) if W.sym else(m,):
            a1=0. if u()<.4 else 12*u()**2; a2=a1+np.exp(rng.uniform(-6,1)); e1=0. if u()<.5 else .13*u(); e2=e1+(.1353-e1)*u()**3; big=not W.sym; L=(lambda a,b:D.other.L(a,-a-b)) if big else D.L; U,falls,down,_=tail1(D,(a1,a2,e1,e2),big)
            for _ in range(3):
                a,e=between(a1,a2),between(e1,e2); v=L(a,-e.log()); held(law+"T1",v,U,(a1,a2,e1,e2))
                if falls: rows=[w for w in D.rows if w[2]>=0]; held(law+"T1 power edge",v,total(D.edge(a,rows),rows),(a,e))
                if down: held(law+"T1 flat edge",v,L(F(1e-30),-e.log()),(a,e))
        if not W.sym:
            Z=float(rng.choice([1.5,3.25])); h1=0. if u()<.4 else 10*u()**2; h2=h1+np.exp(rng.uniform(-6,1)); top_=h2*np.exp(-Z); a1=0. if u()<.5 else top_*u(); a2=a1+(top_-a1)*u()**2+1e-12; U,falls,corner,_=tail2(s,(h1,h2,a1,a2),Z)
            for _ in range(3):
                h,a=between(h1,h2),between(a1,a2); b=(h/a).log()
                if not b>=Z: continue
                v=s.L(a,b); held(law+"T2",v,U,(h1,h2,a1,a2,Z)); rows=[w for w in s.rows if w[2]>=0]
                if falls or corner: held(law+("T2 edge" if falls else "T2 corner"),v,total(s.edge(h if falls else F(1e-30),rows),rows),(h,a))
            A,H=float(np.exp(rng.uniform(1,4))),float(np.exp(rng.uniform(2,7))); U=far_tail(s,A,H,Z); h=H*(1+rng.exponential(1)*(u()<.8)); a=min(A,h*np.exp(-Z))*(u()**2+1e-9); held(law+"far tail",s.L(F(a),(F(h)/F(a)).log()),U,(A,H,h,a))
        A=float(np.exp(rng.uniform(0,5))); j=int(rng.integers(0,s.M+1)); x=[s.t[j-1] if j else None,s.t[j] if j<s.M else None]; x=[x[0] if x[0] is not None else (None if u()<.5 else F(-2*u()-.1)),x[1] if x[1] is not None else (None if u()<.5 else F(1.1+2*u()))]
        if x[0] is not None and x[1] is not None: y=x[0]+(x[1]-x[0])*F(u()*.9); x=[y,y+(x[1]-y)*F(u())] if u()<.6 else x
        for octave in(True,False):
            U=cell(s,A,j,*x,octave); g=F(rng.exponential(1)); at=x[1]-g if x[0] is None else x[0]+g if x[1] is None else x[0]+(x[1]-x[0])*F(u()); a=F(A)*F(1+u() if octave else np.exp(rng.exponential(.7)*(u()<.8)))
            if abs(float(a*at))<600: held(law+("octave" if octave else "beyond"),s.L(a,-a*at),U,(A,j,*[v for v in x if v is not None]))
    if lo==hi and not exact:
        t=Touch(s,lo)
        for x in(3.,5.,9.):
            a=F(x/float(t.d)); s1=F(t.mid+rng.normal()); s2=s1+F(.5*u()); aa=a*F(np.exp(rng.exponential(.3))); held(law+"touch: over",s.L(aa,s1+(s2-s1)*F(u())-aa*s.t[lo]),t.over(a,s1,s2)); r=t.reach(a)
            if r: held(law+"touch: near",s.L(aa,r[0]+(r[1]-r[0])*F(u())-aa*s.t[lo]),t.B,(x,)); held(law+"touch: near",s.L(aa,F(t.mid+rng.normal(0,.01))-aa*s.t[lo]),t.B,(x,))
            held(law+"touch: ends",s.L(aa,F(rng.uniform(-.5,.5))*aa*t.d-aa*s.t[lo]),t.ends(a,None))
    if all((w[2]>=0 and w[3]<s.M) or not (w[5] or w[0]>=0 and w[1]<s.M) for w in s.rows):
        f=Flat(s); flat=sum((w[4]*((one if w[5] else s.t[w[1]]-s.t[w[0]])/(s.t[w[3]]-s.t[w[2]])).log() for w in f.closed),zero)+shares(f.u,f.v)
        for a0 in(.0625,.015625):
            if f.column(a0,None if W.sym else 1.5,48):
                for _ in range(5): held(law+"flat column",s.L(F(a0*u()+1e-9),F(rng.uniform(-9,9 if W.sym else 1.5))),flat)
            if not W.sym and f.corner(a0,1.5): h=a0*u()+1e-9; a=h*np.exp(-1.5)*u()+1e-12; held(law+"flat corner",s.L(F(a),(F(h)/F(a)).log()),flat)
# units put together: the same likelihood
t0=time.time()
while time.time()-t0<float(sys.argv[2])/10:
    k+=1; name,data=(odd,small)[k%2](k)
    if name not in LAWS: continue
    s,r=Data(name,**data),Data(name,*cancelled(name,**data))
    if s.none or r.none or s.N==r.N: continue
    y,z=([arb(v).log() if D.log else arb(v) for v in D.ages] for D in(s,r)); m,w=F(rng.normal()*2)+y[0],F(np.exp(rng.normal()))*(y[-1]-y[0]); seen["fewer units"]+=1
    if not (s.L((y[-1]-y[0])/w,(y[0]-m)/w)+s.off-r.L((z[-1]-z[0])/w,(z[0]-m)/w)-r.off).contains(0): faults["fewer units"]+=1; print("FAULT fewer units",k,name)
print({t:"%d, nearest %.1g"%(seen[t],closest.get(t,0)) for t in sorted(seen)},"faults",dict(faults))
# false claims: a start that is not the best, a limit law said to be higher than it is
C=Counter(); t0=time.time(); import certify_laws as laws
while time.time()-t0<float(sys.argv[2])/3:
    k+=1; name,data=(odd,small)[k%2](k)
    if name not in LAWS: continue
    r=laws.certify(name,**data,budget=4000)
    if r[0]!="highest" or r[2].get("reached") or r[2].get("common"): continue
    P=problem(name,**data); P=P.mirrored() if name=="GumbelLEV" else P; a,b=start(P)[1]; C["not the best: "+laws.certify(name,**data,at=(a*1.02,b*1.02-.02),budget=3000)[0][:4]]+=1
print("false claims:",dict(C))
