"""core2 with accurate small terms, a working range, points where they are needed, and the places of the level points."""
from core2 import *
import core2
_B=[1/12,-1/720,1/30240,-1/1209600,1/47900160,-691/1307674368000]
def phi(w):
    """w/(e^w-1) - 1 + 0, its first two slopes; without loss for small w"""
    small=np.abs(w)<.7; W=np.where(small,1.,w); em=np.expm1(W); a=W/em-1; b=1/em-W*(em+1)/em**2; c=-2*(em+1)/em**2-W*(em+1)/em**2+2*W*(em+1)**2/em**3
    u=np.where(small,w,0); A=-u/2; B=-.5+0*u; C=0*u
    for k,q in enumerate(_B): p=2*k+2; A=A+q*u**p; B=B+q*p*u**(p-1); C=C+q*p*(p-1)*u**(p-2)
    return np.where(small,A,a),np.where(small,B,b),np.where(small,C,c)
class D3(core2.D):
    def __init__(s,d):
        super().__init__(d); s.LT=(s.w*s.kind).sum(); s.c0=round(s.N+s.LT,9)   # the ones that cancel, added up exactly
        # L_b = E(w)*w'/w with w' = d w/d b
        s.tw=(s.w*np.where(s.kind,s.b,0)).sum()+s.NX; s.few=1e-13*s.tot
    def all(s,f,b):
        """l_f, l_b, l_ff, l_fb, l_bb (index 1..5); index 0 is not used"""
        f=np.asarray(f); b=np.asarray(b); cap=690.; Eb=f+b*s.tb; over=Eb.real>cap; zb=np.exp(np.where(over,0,Eb))
        gap=np.where(s.A,s.tb-s.ta,1.); fall=np.where(s.A,-np.expm1(-b*gap),1.); w=zb*fall
        # w = zb*fall ; w_b/w = tb + gap e^{-b gap}/fall =: tb + r ; r_b = -gap^2 e^{-bg}/fall^2
        eg=np.where(s.A,np.exp(-b*gap),0.); r=np.where(s.A,gap*eg/fall,0.); rb=np.where(s.A,-gap**2*eg/fall**2,0.); m=s.tb+r
        dead=s.K&(over|(w.real>200.)); W=np.where(dead,1.,w); P,P1,_=phi(np.where(s.K,W,1.))
        # L piece: d/df log(1-e^-w) = w/(e^w-1) = 1+P ; d/db = (1+P) m ; second: P1 w ; P1 w m ; P1 w m^2 + (1+P) rb
        P=np.where(dead,-1.,P); Q=np.where(dead,0.,P1*np.where(s.K,W,0))
        Wt=s.W; S_=~s.K; ww=np.where(S_,np.where(over,1e300,w),0)
        o1=s.c0+(Wt*np.where(s.K,P,-ww)).sum(0); o2=s.tw+(Wt*np.where(s.K,r+P*m,-ww*m)).sum(0)
        o3=(Wt*np.where(s.K,Q,-ww)).sum(0); o4=(Wt*np.where(s.K,Q*m,-ww*m)).sum(0); o5=(Wt*np.where(s.K,Q*m*m+(1+P)*rb,-ww*(m*m+rb))).sum(0)
        if s.N:
            o2=o2+s.N/b; o5=o5-s.N/b**2   # (its -z is in the pieces already)
        return [None,o1,o2,o3,o4,o5]
    def real(s,b,near=None):
        b=np.asarray(b,float); lo,hi=-80.-b,10.+b
        for _ in range(44 if near is None else 0):
            m=.5*(lo+hi); up=s.all(m,b)[1]>0; lo=np.where(up,m,lo); hi=np.where(up,hi,m)
        f=.5*(lo+hi) if near is None else near
        for _ in range(3):
            q=s.all(f,b); g=f-q[1]/q[3]; f=np.where(np.isfinite(g)&(np.abs(g-f)<.5),g,f)
        return f
    def quick(s,b):
        """the best f, from those already known nearby by Newton; from scratch where that does not settle"""
        b=np.asarray(b,float); known=getattr(s,"known",None)
        if known is None or len(known[0])<30: f=s.real(b)
        else:
            f=np.interp(b,*known)
            for _ in range(7):
                q=s.all(f,b); st=(q[1]/q[3]).real; f=f-np.where(np.isfinite(st),np.clip(st,-1,1),0)
            bad=~(np.isfinite(st)&(np.abs(st)<1e-10*(1+np.abs(f)))&(q[3].real<0)&(b>=known[0][0])&(b<=known[0][-1]))
            if bad.any(): f=np.where(bad,0,f); f[bad]=s.real(b[bad])
        if known is None or len(known[0])<4000:
            B=np.r_[b,known[0]] if known else b; F=np.r_[f,known[1]] if known else f; k=np.isfinite(F); B,F=B[k],F[k]; B,i=np.unique(B,return_index=True); s.known=(B,F[i])
        return f
    def GG(s,x):
        """b G and its slope in v on the real line"""
        b=shape(x); f=s.quick(b); g,dg=s.G(f,b); j=dshape(x); return b*g,(b*dg+g)*j,f
def window(d,v0,v1,few=1e-7,N=60):
    """the part of [v0, v1] where the slope can be told from rounding, and the signs at its ends"""
    x=np.unique(np.r_[np.linspace(v0,v1,N+1),np.linspace(v0,min(v1,12.),N+1)]); g,dg,f=d.GG(x); live=np.isfinite(g)&(np.abs(g)>few*d.tot)
    k=np.flatnonzero(live); return x,g,dg,f,k[0],k[-1]
def real_count(d,v0,v1,start=9,turn=np.pi/3,most=2000):
    """the turning of (bG, eps (bG)') with points added until no step turns far, at more than one eps"""
    x=np.linspace(v0,v1,start); g,dg,_=d.GG(x); used=start
    while True:
        h=np.diff(x); 
        # each step: with eps = its own length, the cubic through both ends must not be able to hide a pair: use the turn of the arrow at eps = h
        a=np.arctan2(h*dg[:-1],g[:-1]); b=np.arctan2(h*dg[1:],g[1:]); t=np.abs((b-a+np.pi)%(2*np.pi)-np.pi)
        far=(t>turn)&(h>1e-9)
        if not far.any() or used>most: break
        m=.5*(x[:-1]+x[1:])[far]; gm,dm,_=d.GG(m); used+=len(m); x=np.r_[x,m]; o=np.argsort(x); x=x[o]; g=np.r_[g,gm][o]; dg=np.r_[dg,dm][o]
    return int((np.diff(np.sign(g))!=0).sum()),used,x,g,dg
